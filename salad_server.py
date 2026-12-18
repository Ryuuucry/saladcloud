#!/usr/bin/env python3
"""salad_server.py — AtomicChat Qwen4-35B-A3B Uncensored (GSQ/RCO) + MCP + CloakBrowser.

Supports RTX 5090 (32 GB) and RTX 3090/4090 (24 GB) on SaladCloud with:
- Auto GPU & disk-aware variant selection (IQ4_XS-GSQ / IQ3_S-GSQ) + shared Repair LoRA
- PLE CPU offload (-ot per_layer_token_embd=CPU), lazy-mmap for 24 GB RAM, and optional MTP
- Fast (no-think) and -think OpenAI /v1 aliases with non-blocking SSE keepalive pings
- Conservative loop breaker & per-turn finish_reason logging for tool-stop debugging
- Streamable HTTP /mcp workspace tools (capped head+tail output) + optional CloakBrowser tool
"""

import asyncio
import hmac
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse


# ==============================================================================
# Configuration (Supports All 19 SaladCloud Qwen 4 Environment Variables)
# ==============================================================================
def env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


HOST = os.getenv("HOST", "::")
PORT = int(os.getenv("PORT", "8080"))
INTERNAL_LLAMA_PORT = int(os.getenv("INTERNAL_LLAMA_PORT", "8081"))

API_KEY = os.getenv("API_KEY", "").strip()
MCP_TOKEN = os.getenv("MCP_TOKEN", "").strip()

HF_REPO = os.getenv("HF_REPO", "AtomicChat/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF").strip()
RAW_VARIANT = os.getenv("VARIANT", "auto").strip()
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "qwen4-35b-a3b").strip()
THINK_ALIAS = f"{MODEL_ALIAS}-think"

USE_REPAIR_LORA = env_bool("USE_REPAIR_LORA", True)
REPAIR_LORA_FILE = os.getenv(
    "REPAIR_LORA_FILE", "Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf"
).strip()
ENABLE_MTP = env_bool("ENABLE_MTP", True)
MTP_DRAFT_MAX = max(1, int(os.getenv("MTP_DRAFT_MAX", "2")))
CLEAN_OLD_MODELS = env_bool("CLEAN_OLD_MODELS", True)
ENABLE_LOOP_BREAKER = env_bool("ENABLE_LOOP_BREAKER", True)
USE_LOOPGUARD_TEMPLATE = env_bool("USE_LOOPGUARD_TEMPLATE", True)

ENABLE_WORKSPACE_MCP = env_bool("ENABLE_WORKSPACE_MCP", True)
USE_CLOAKBROWSER = env_bool("USE_CLOAKBROWSER", True)
CLOAKBROWSER_LICENSE_KEY = os.getenv("CLOAKBROWSER_LICENSE_KEY", "").strip()
CLOAKBROWSER_HUMANIZE = env_bool("CLOAKBROWSER_HUMANIZE", True)
CLOAKBROWSER_GEOIP = env_bool("CLOAKBROWSER_GEOIP", False)
INSTALL_BROWSER = env_bool("INSTALL_BROWSER", True)

THINK_HARD_BUDGET = max(0, int(os.getenv("THINK_HARD_BUDGET", "1024")))
SSE_KEEPALIVE_SEC = float(
    os.getenv("KEEPALIVE_INTERVAL") or os.getenv("SSE_KEEPALIVE_SEC") or "10.0"
)
MIN_FREE_VRAM_MIB = int(os.getenv("MIN_FREE_VRAM_MIB", "600"))

# Download speed watchdog & MCP output caps (prevents 100s SaladCloud gateway timeouts)
AUTO_REALLOCATE = env_bool("AUTO_REALLOCATE", True)
MIN_DOWNLOAD_MBPS = float(os.getenv("MIN_DOWNLOAD_MBPS", "15.0"))
MCP_MAX_OUTPUT_CHARS = max(512, int(os.getenv("MCP_MAX_OUTPUT_CHARS", "12000")))
MCP_MAX_LIST_ENTRIES = max(10, int(os.getenv("MCP_MAX_LIST_ENTRIES", "200")))

_RAW_CTX = os.getenv("CTX_CANDIDATES", "").strip()
CTX_OVERRIDE: Optional[List[int]] = (
    [int(x.strip()) for x in _RAW_CTX.split(",") if x.strip()]
    if _RAW_CTX
    else None
)

MODEL_CACHE_DIR = Path(os.getenv("MODEL_CACHE_DIR", "/tmp/models"))
WORKSPACE_DIR = Path(os.getenv("WORKSPACE_DIR", "/workspace"))
LLAMA_LOG_PATH = Path("/tmp/llama_server.log")

RUNTIME: Dict[str, Any] = {
    "ready": False,
    "phase": "initializing",
    "error": None,
    "gpu_name": None,
    "vram_total_mib": 0,
    "ram_total_gib": 0.0,
    "disk_free_gb": 0.0,
    "gpu_profile": None,
    "variant": None,
    "gguf_path": None,
    "lora_path": None,
    "chosen_ctx": None,
    "mtp_active": False,
    "lazy_mode_active": False,
    "browser_ready": False,
    "browser_error": None,
    "served_model": MODEL_ALIAS,
    "think_model": THINK_ALIAS,
    "llama_proc": None,
    "llama_log_fh": None,
}

WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def set_phase(phase: str) -> None:
    RUNTIME["phase"] = phase
    log(f"PHASE -> {phase}")


def tail_file(path: Path, lines: int = 35) -> str:
    if not path.exists():
        return "(no log file)"
    try:
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(content[-lines:])
    except Exception as e:
        return f"(failed to read log: {e})"


# ==============================================================================
# System / GPU Inspection & SaladCloud Helpers
# ==============================================================================
def gpu_vram_info() -> Tuple[str, int, int, int]:
    """Returns (gpu_name, used_mib, free_mib, total_mib)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        rows = [
            [col.strip() for col in line.split(",")]
            for line in out.splitlines()
            if line.strip()
        ]
        valid = [r for r in rows if len(r) >= 4]
        if not valid:
            return "unknown (empty nvidia-smi)", 0, 0, 0
        name = valid[0][0]
        used = sum(int(r[1]) for r in valid)
        free = min(int(r[2]) for r in valid)
        total = sum(int(r[3]) for r in valid)
        return name, used, free, total
    except Exception as e:
        return f"unknown ({e})", 0, 0, 0


def system_ram_gib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb / (1024 * 1024)
    except Exception:
        pass
    return 0.0


def disk_free_gb(path: Path) -> float:
    try:
        usage = shutil.disk_usage(path)
        return usage.free / 1e9
    except Exception:
        return 0.0


def select_gpu_profile(gpu_name: str, total_mib: int, free_disk_gb: float) -> Dict[str, Any]:
    """Picks Qwen4 GSQ variant & context ladder for RTX 5090 (32 GB), 3090 (24 GB), or 48 GB+."""
    low = gpu_name.lower()

    if total_mib >= 44000:
        default_var = "Q4_K_M-GSQ" if free_disk_gb >= 45.0 else "IQ3_S-GSQ"
        return {
            "profile": "gpu-48gb+",
            "ctx_candidates": [262144, 196608, 131072, 65536, 32768],
            "default_variant": default_var,
        }

    if "5090" in low or (28000 <= total_mib < 44000):
        # IQ4_XS-GSQ is ~34 GB; use it if disk has >= 42 GB free, else IQ3_S-GSQ (~28.1 GB)
        default_var = "IQ4_XS-GSQ" if free_disk_gb >= 42.0 else "IQ3_S-GSQ"
        return {
            "profile": "rtx-5090-32gb",
            "ctx_candidates": [131072, 98304, 65536, 49152, 32768],
            "default_variant": default_var,
        }

    return {
        "profile": "rtx-3090-24gb",
        "ctx_candidates": [65536, 49152, 32768, 16384],
        "default_variant": "IQ3_S-GSQ",
    }


def trigger_salad_reallocate(reason: str) -> None:
    """Calls SaladCloud IMDS to drop a slow residential node and request a new host."""
    log(f"TRIGGERING SALAD REALLOCATE: {reason}")
    try:
        req = urllib.request.Request(
            "http://169.254.169.254/v1/reallocate",
            data=json.dumps({"reason": reason}).encode("utf-8"),
            headers={"Metadata": "true", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            log(f"IMDS reallocate response: {resp.status}")
    except Exception as e:
        log(f"IMDS reallocate call failed (exiting so Salad restarts): {e}")
    os._exit(1)


# ==============================================================================
# Hugging Face Model & Repair LoRA Download with Speed Watchdog
# ==============================================================================
def fetch_hf_repo_files(repo_id: str) -> List[str]:
    api_url = f"https://huggingface.co/api/models/{repo_id}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "salad-qwen4-server/2.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        meta = json.loads(resp.read().decode("utf-8"))
    return [s["rfilename"] for s in meta.get("siblings", []) if s.get("rfilename")]


def resolve_hf_model_and_lora(repo_id: str, variant: str) -> Tuple[str, Optional[str]]:
    files = fetch_hf_repo_files(repo_id)
    ggufs = [
        f
        for f in files
        if f.endswith(".gguf")
        and "mmproj" not in f.lower()
        and "lora" not in f.lower()
        and "dflash" not in f.lower()
        and "mtp" not in f.lower()
    ]
    if not ggufs:
        raise RuntimeError(f"No model .gguf files found in {repo_id}")

    vlow = variant.lower()
    exact = [f for f in ggufs if vlow in f.lower()]
    if not exact and "-" in vlow:
        base_q = vlow.split("-", 1)[0]
        exact = [f for f in ggufs if base_q in f.lower() and "gsq" in f.lower()]
        if not exact:
            exact = [f for f in ggufs if base_q in f.lower()]

    if exact:
        exact.sort(
            key=lambda name: ("-00001-of-" in name, "v6" not in name.lower(), len(name), name)
        )
        model_file = exact[0]
    else:
        log(
            f"WARNING: Variant '{variant}' not matched in {repo_id}; falling back to IQ3_S or first GGUF."
        )
        fallback = [f for f in ggufs if "iq3_s" in f.lower()] or sorted(ggufs)
        model_file = fallback[0]

    lora_file: Optional[str] = None
    if USE_REPAIR_LORA:
        lora_matches = [f for f in files if f.lower().endswith(REPAIR_LORA_FILE.lower())]
        if not lora_matches:
            lora_matches = [
                f
                for f in files
                if "repair" in f.lower() and "lora" in f.lower() and f.endswith(".gguf")
            ]
        if lora_matches:
            lora_file = sorted(lora_matches)[0]
        else:
            log("WARNING: USE_REPAIR_LORA=true but no Repair LoRA .gguf was found in HF_REPO.")

    return model_file, lora_file


def cleanup_old_models(cache_dir: Path, keep_names: List[str]) -> None:
    if not CLEAN_OLD_MODELS:
        return
    keep_set = {os.path.basename(n) for n in keep_names if n}
    for entry in cache_dir.iterdir():
        if entry.is_file() and entry.name not in keep_set and (
            entry.name.endswith(".gguf") or entry.name.endswith(".part")
        ):
            try:
                size_gb = entry.stat().st_size / 1e9
                entry.unlink()
                log(f"CLEAN_OLD_MODELS removed {entry.name} ({size_gb:.2f} GB)")
            except Exception as e:
                log(f"Failed to remove old model file {entry.name}: {e}")


def download_hf_file(
    repo_id: str, rfilename: str, cache_dir: Path, enforce_watchdog: bool
) -> Path:
    url = f"https://huggingface.co/{repo_id}/resolve/main/{rfilename}"
    dest = cache_dir / os.path.basename(rfilename)
    tmp_dest = cache_dir / (os.path.basename(rfilename) + ".part")

    total_bytes = 0
    try:
        head_req = urllib.request.Request(
            url, method="HEAD", headers={"User-Agent": "salad-qwen4-server/2.0"}
        )
        with urllib.request.urlopen(head_req, timeout=20) as hresp:
            total_bytes = int(hresp.headers.get("Content-Length", "0"))
    except Exception:
        pass

    if dest.exists() and total_bytes > 0 and dest.stat().st_size == total_bytes:
        log(f"Using cached file: {dest.name} ({total_bytes / 1e9:.2f} GB)")
        return dest

    set_phase(f"Downloading {dest.name} ({total_bytes / 1e9:.2f} GB)...")
    req = urllib.request.Request(url, headers={"User-Agent": "salad-qwen4-server/2.0"})
    start_ts = time.time()
    last_log_ts = start_ts
    downloaded = 0
    chunk_size = 8 * 1024 * 1024

    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_dest, "wb") as out:
        if total_bytes == 0:
            total_bytes = int(resp.headers.get("Content-Length", "0"))
        while True:
            buf = resp.read(chunk_size)
            if not buf:
                break
            out.write(buf)
            downloaded += len(buf)
            now = time.time()
            elapsed = now - start_ts

            if now - last_log_ts >= 5.0:
                mb_s = (downloaded / 1_000_000) / max(elapsed, 0.1)
                pct = (downloaded / total_bytes * 100) if total_bytes else 0.0
                log(
                    f"Downloading [{dest.name}]: {pct:5.1f}% | "
                    f"{downloaded / 1e9:.2f}/{total_bytes / 1e9:.2f} GB | {mb_s:.1f} MB/s"
                )
                last_log_ts = now

                nearly_done = total_bytes > 0 and downloaded >= total_bytes * 0.90
                if (
                    enforce_watchdog
                    and AUTO_REALLOCATE
                    and elapsed >= 35.0
                    and not nearly_done
                    and mb_s < MIN_DOWNLOAD_MBPS
                ):
                    trigger_salad_reallocate(
                        f"Slow download speed ({mb_s:.1f} MB/s < {MIN_DOWNLOAD_MBPS:.1f} MB/s)"
                    )

    tmp_dest.replace(dest)
    total_elapsed = max(time.time() - start_ts, 0.1)
    avg_mb_s = (downloaded / 1_000_000) / total_elapsed
    log(f"Download complete: {dest.name} in {total_elapsed:.1f}s (avg {avg_mb_s:.1f} MB/s)")
    return dest


# ==============================================================================
# CloakBrowser Optional Installer & Runner
# ==============================================================================
def ensure_cloakbrowser_ready() -> None:
    if not USE_CLOAKBROWSER:
        return
    if CLOAKBROWSER_LICENSE_KEY:
        os.environ["CLOAKBROWSER_LICENSE_KEY"] = CLOAKBROWSER_LICENSE_KEY

    try:
        import cloakbrowser  # noqa: F401

        RUNTIME["browser_ready"] = True
        log("CloakBrowser package already installed.")
        return
    except ImportError:
        pass

    if not INSTALL_BROWSER:
        RUNTIME["browser_error"] = "cloakbrowser not installed and INSTALL_BROWSER=false"
        log(f"CloakBrowser skipped: {RUNTIME['browser_error']}")
        return

    pkg = "cloakbrowser[geoip]" if CLOAKBROWSER_GEOIP else "cloakbrowser"
    log(f"Installing {pkg} in background...")
    try:
        cmd = [sys.executable, "-m", "pip", "install", "--break-system-packages", "-q", pkg]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if res.returncode != 0:
            cmd = [sys.executable, "-m", "pip", "install", "-q", pkg]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if res.returncode != 0:
            raise RuntimeError(res.stderr.strip()[:500] or f"pip exit {res.returncode}")

        # Install common Chromium runtime libs quietly if missing
        subprocess.run(
            [
                "bash",
                "-lc",
                "apt-get update -qq && apt-get install -y -qq "
                "libnss3 libatk1.0-0 libatk-bridge2.0-0 libcups2 libdrm2 "
                "libxkbcommon0 libxcomposite1 libxdamage1 libxfixes3 libxrandr2 libgbm1 "
                ">/dev/null 2>&1 || true; "
                "(apt-get install -y -qq libasound2t64 || apt-get install -y -qq libasound2) "
                ">/dev/null 2>&1 || true",
            ],
            timeout=180,
        )
        RUNTIME["browser_ready"] = True
        log("CloakBrowser installed and ready.")
    except Exception as e:
        RUNTIME["browser_ready"] = False
        RUNTIME["browser_error"] = str(e)
        log(f"CloakBrowser install failed (LLM + workspace MCP still active): {e}")


def run_cloakbrowser_fetch(url: str, wait_ms: int = 1500) -> Tuple[str, bool]:
    if not USE_CLOAKBROWSER:
        return "[error] CloakBrowser is disabled (USE_CLOAKBROWSER=false).", True
    if not RUNTIME["browser_ready"]:
        return (
            f"[error] CloakBrowser is not ready yet: {RUNTIME['browser_error'] or 'installing'}",
            True,
        )

    try:
        from cloakbrowser import launch

        launch_kwargs: Dict[str, Any] = {
            "headless": True,
            "humanize": CLOAKBROWSER_HUMANIZE,
        }
        if CLOAKBROWSER_LICENSE_KEY:
            launch_kwargs["license_key"] = CLOAKBROWSER_LICENSE_KEY
        if CLOAKBROWSER_GEOIP:
            launch_kwargs["geoip"] = True

        browser = launch(**launch_kwargs)
        try:
            page = browser.new_page()
            page.goto(url, wait_until="domcontentloaded", timeout=35000)
            if wait_ms > 0:
                page.wait_for_timeout(min(wait_ms, 10000))
            title = page.title() or ""
            final_url = page.url
            text = page.inner_text("body") if page.locator("body").count() > 0 else ""
            header = f"URL: {final_url}\nTITLE: {title}\n---\n"
            body = _truncate_head_tail(
                text.strip(),
                max(500, MCP_MAX_OUTPUT_CHARS - len(header)),
                "page text truncated to prevent context/timeout overflow",
            )
            return header + body, False
        finally:
            browser.close()
    except Exception as e:
        return f"[error] CloakBrowser failed: {e}", True


# ==============================================================================
# llama-server Flag Detection, Launcher & VRAM Probing
# ==============================================================================
def find_llama_server_bin() -> str:
    for candidate in [
        shutil.which("llama-server"),
        "/app/llama-server",
        "/usr/local/bin/llama-server",
        "/opt/llama.cpp/build/bin/llama-server",
    ]:
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    raise RuntimeError("llama-server binary not found in PATH or standard directories.")


def probe_llama_help(llama_bin: str) -> str:
    try:
        res = subprocess.run([llama_bin, "--help"], capture_output=True, text=True, timeout=15)
        return (res.stdout or "") + "\n" + (res.stderr or "")
    except Exception:
        return ""


def stop_llama_server() -> None:
    proc = RUNTIME.get("llama_proc")
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    RUNTIME["llama_proc"] = None

    fh = RUNTIME.get("llama_log_fh")
    if fh is not None:
        try:
            fh.close()
        except Exception:
            pass
    RUNTIME["llama_log_fh"] = None


def start_llama_server(
    gguf_path: Path,
    lora_path: Optional[Path],
    ctx_size: int,
    ram_gib: float,
    use_mtp: bool,
) -> None:
    stop_llama_server()
    llama_bin = find_llama_server_bin()
    help_text = probe_llama_help(llama_bin)

    log_fh = open(LLAMA_LOG_PATH, "w", encoding="utf-8")
    RUNTIME["llama_log_fh"] = log_fh

    # Keep per_layer_token_embd (20B N-gram table) on CPU so active MoE layers + KV stay on GPU
    cmd = [
        llama_bin,
        "-m", str(gguf_path),
        "--alias", MODEL_ALIAS,
        "--host", "127.0.0.1",
        "--port", str(INTERNAL_LLAMA_PORT),
        "-ngl", "99",
        "-ot", "per_layer_token_embd=CPU",
        "-c", str(ctx_size),
        "--jinja",
        "-b", "2048",
        "-ub", "512",
        "--parallel", "1",  # Required: Qwen4 + draft-mtp can crash with parallel > 1
    ]

    if "--flash-attn" in help_text:
        cmd.extend(["--flash-attn", "on"])

    if lora_path is not None and lora_path.exists():
        cmd.extend(["--lora", str(lora_path)])

    # Use lazy mmap when container RAM is under 48 GB so the ~38 GB N-gram table never OOMs 24 GB RAM
    use_lazy = ram_gib <= 0 or ram_gib < 48.0
    RUNTIME["lazy_mode_active"] = False
    if use_lazy and "--lazy-mode" in help_text:
        if "--load-mode" in help_text:
            cmd.extend(["--load-mode", "mmap"])
        cmd.extend(["--lazy-mode", "on"])
        RUNTIME["lazy_mode_active"] = True

    RUNTIME["mtp_active"] = False
    if use_mtp and "--spec-type" in help_text:
        cmd.extend(["--spec-type", "draft-mtp", "--spec-draft-n-max", str(MTP_DRAFT_MAX)])
        RUNTIME["mtp_active"] = True

    log(
        f"Launching llama-server (CTX={ctx_size:,}, MTP={RUNTIME['mtp_active']}, "
        f"LAZY={RUNTIME['lazy_mode_active']}): {' '.join(cmd)}"
    )
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
    RUNTIME["llama_proc"] = proc

    health_url = f"http://127.0.0.1:{INTERNAL_LLAMA_PORT}/health"
    deadline = time.time() + 240
    while time.time() < deadline:
        if proc.poll() is not None:
            log(f"llama-server log tail:\n{tail_file(LLAMA_LOG_PATH)}")
            stop_llama_server()
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(health_url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.5)

    log(f"llama-server timeout log tail:\n{tail_file(LLAMA_LOG_PATH)}")
    stop_llama_server()
    raise RuntimeError("Timed out waiting for llama-server /health.")


def bootstrap_worker() -> None:
    try:
        RUNTIME["error"] = None
        gpu_name, used_mib, free_mib, total_mib = gpu_vram_info()
        ram_gib = system_ram_gib()
        free_gb = disk_free_gb(MODEL_CACHE_DIR)
        profile = select_gpu_profile(gpu_name, total_mib, free_gb)

        candidates = list(CTX_OVERRIDE) if CTX_OVERRIDE else list(profile["ctx_candidates"])
        effective_variant = (
            profile["default_variant"]
            if (not RAW_VARIANT or RAW_VARIANT.lower() == "auto")
            else RAW_VARIANT
        )

        RUNTIME["gpu_name"] = gpu_name
        RUNTIME["vram_total_mib"] = total_mib
        RUNTIME["ram_total_gib"] = round(ram_gib, 1)
        RUNTIME["disk_free_gb"] = round(free_gb, 1)
        RUNTIME["gpu_profile"] = profile["profile"]
        RUNTIME["variant"] = effective_variant

        log(
            f"Hardware: {gpu_name} (VRAM {free_mib}/{total_mib} MiB free) | "
            f"RAM={ram_gib:.1f} GiB | DiskFree={free_gb:.1f} GB"
        )
        log(
            f"Profile={profile['profile']} | variant={effective_variant} | "
            f"ctx_ladder={candidates} | min_free_vram={MIN_FREE_VRAM_MIB} MiB"
        )

        # Install CloakBrowser concurrently in background so model download starts immediately
        if USE_CLOAKBROWSER:
            threading.Thread(target=ensure_cloakbrowser_ready, daemon=True).start()

        model_rfile, lora_rfile = resolve_hf_model_and_lora(HF_REPO, effective_variant)
        cleanup_old_models(MODEL_CACHE_DIR, [model_rfile, lora_rfile or ""])

        gguf_path = download_hf_file(HF_REPO, model_rfile, MODEL_CACHE_DIR, enforce_watchdog=True)
        RUNTIME["gguf_path"] = str(gguf_path)

        lora_path: Optional[Path] = None
        if lora_rfile:
            lora_path = download_hf_file(
                HF_REPO, lora_rfile, MODEL_CACHE_DIR, enforce_watchdog=False
            )
            RUNTIME["lora_path"] = str(lora_path)

        last_err: Optional[Exception] = None
        mtp_modes = [True, False] if ENABLE_MTP else [False]

        for use_mtp in mtp_modes:
            for idx, ctx in enumerate(candidates):
                set_phase(f"Loading {gguf_path.name} (CTX={ctx:,}, MTP={use_mtp})...")
                try:
                    start_llama_server(gguf_path, lora_path, ctx, ram_gib, use_mtp=use_mtp)
                    _, post_used, post_free, post_total = gpu_vram_info()
                    log(
                        f"llama-server healthy at CTX={ctx:,} (MTP={RUNTIME['mtp_active']}) | "
                        f"used={post_used} MiB free={post_free} MiB total={post_total} MiB"
                    )
                    if post_total > 0 and idx < len(candidates) - 1 and post_free < MIN_FREE_VRAM_MIB:
                        log(
                            f"Free VRAM ({post_free} MiB) below safety margin "
                            f"({MIN_FREE_VRAM_MIB} MiB); stepping down context..."
                        )
                        stop_llama_server()
                        continue

                    RUNTIME["chosen_ctx"] = ctx
                    RUNTIME["ready"] = True
                    set_phase("ready")
                    return
                except Exception as e:
                    last_err = e
                    log(f"Launch failed (CTX={ctx:,}, MTP={use_mtp}): {e}")
            if use_mtp:
                log("Retrying context ladder with MTP disabled...")

        raise RuntimeError(f"All launch attempts failed. Last error: {last_err}")
    except Exception as e:
        RUNTIME["ready"] = False
        RUNTIME["error"] = str(e)
        set_phase("failed")
        log(f"BOOTSTRAP FAILED: {e}")


# ==============================================================================
# MCP Tools (/mcp): Workspace Bash/Files + Optional CloakBrowser
# ==============================================================================
def build_mcp_tools() -> List[Dict[str, Any]]:
    tools: List[Dict[str, Any]] = []
    if ENABLE_WORKSPACE_MCP:
        tools.extend(
            [
                {
                    "name": "run_command",
                    "description": (
                        "Execute a bash shell command inside the SaladCloud Linux container. "
                        f"Output is capped at {MCP_MAX_OUTPUT_CHARS:,} chars (head+tail kept); "
                        "pipe verbose output through head, tail, or grep."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string", "description": "Bash command to run"},
                            "cwd": {
                                "type": "string",
                                "description": "Working directory (default /workspace)",
                            },
                            "timeout": {
                                "type": "integer",
                                "description": "Timeout in seconds (default 60, max 300)",
                            },
                        },
                        "required": ["command"],
                    },
                },
                {
                    "name": "read_file",
                    "description": (
                        "Read text content from a file in the container "
                        f"(max {MCP_MAX_OUTPUT_CHARS:,} chars per call; use offset to paginate)."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Path to file"},
                            "offset": {
                                "type": "integer",
                                "description": "Starting character offset (default 0)",
                            },
                            "max_chars": {
                                "type": "integer",
                                "description": f"Max characters to read (default/max {MCP_MAX_OUTPUT_CHARS:,})",
                            },
                        },
                        "required": ["path"],
                    },
                },
                {
                    "name": "write_file",
                    "description": "Write or overwrite a file in the container.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Destination file path"},
                            "content": {"type": "string", "description": "Text content to write"},
                        },
                        "required": ["path", "content"],
                    },
                },
                {
                    "name": "list_dir",
                    "description": (
                        "List files and directories at a given path "
                        f"(capped at {MCP_MAX_LIST_ENTRIES} entries / {MCP_MAX_OUTPUT_CHARS:,} chars)."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "Directory path (default /workspace)",
                            },
                        },
                    },
                },
            ]
        )
    if USE_CLOAKBROWSER:
        tools.append(
            {
                "name": "browse_url",
                "description": (
                    "Fetch and extract visible page text from a URL using stealth CloakBrowser "
                    f"(output capped at {MCP_MAX_OUTPUT_CHARS:,} chars)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "description": "Full HTTP/HTTPS URL to open"},
                        "wait_ms": {
                            "type": "integer",
                            "description": "Extra settle wait in ms (default 1500, max 10000)",
                        },
                    },
                    "required": ["url"],
                },
            }
        )
    return tools


MCP_TOOLS = build_mcp_tools()


def _resolve_path(raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (WORKSPACE_DIR / p)


def _truncate_head_tail(text: str, limit: int, hint: str) -> str:
    if len(text) <= limit:
        return text
    total = len(text)
    if limit < 300:
        return text[: max(0, limit)]
    marker_tpl = "\n\n...[truncated {omitted:,} of {total:,} chars — {hint}]...\n\n"
    reserve = len(marker_tpl.format(omitted=total, total=total, hint=hint))
    if reserve >= limit - 64:
        short_marker = f"\n...[truncated {total:,} chars]..."
        return text[: max(0, limit - len(short_marker))] + short_marker
    budget = limit - reserve
    head_len = int(budget * 0.35)
    tail_len = budget - head_len
    omitted = total - head_len - tail_len
    marker = marker_tpl.format(omitted=omitted, total=total, hint=hint)
    return text[:head_len] + marker + text[total - tail_len :]


def execute_mcp_tool(name: str, args: Dict[str, Any]) -> Tuple[str, bool]:
    if name == "browse_url":
        url = str(args.get("url", "")).strip()
        if not url:
            return "[error] url is required", True
        raw_wait = args.get("wait_ms")
        wait_ms = 1500 if raw_wait is None else max(0, min(int(raw_wait), 10000))
        return run_cloakbrowser_fetch(url, wait_ms=wait_ms)

    if not ENABLE_WORKSPACE_MCP:
        return f"[error] Workspace MCP is disabled (tool '{name}' unavailable).", True

    if name == "run_command":
        cmd = str(args.get("command", ""))
        cwd = str(args.get("cwd") or WORKSPACE_DIR)
        raw_timeout = args.get("timeout")
        timeout = max(1, min(60 if raw_timeout is None else int(raw_timeout), 300))
        if not os.path.isdir(cwd):
            return f"[error] Working directory does not exist: {cwd}", True
        try:
            res = subprocess.run(
                ["bash", "-lc", cmd],
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            header = f"[exit_code={res.returncode}]\n"
            body = ((res.stdout or "") + (f"\n[stderr]\n{res.stderr}" if res.stderr else "")).strip()
            body_limit = max(200, MCP_MAX_OUTPUT_CHARS - len(header))
            body = _truncate_head_tail(
                body, body_limit, "narrow output with head, tail, grep, or sed"
            )
            return header + body, (res.returncode != 0)
        except subprocess.TimeoutExpired:
            return f"[error] Command timed out after {timeout}s", True
        except Exception as e:
            return f"[error] {e}", True

    if name == "read_file":
        try:
            p = _resolve_path(str(args["path"]))
            if not p.exists():
                return f"[error] File not found: {p}", True
            if p.is_dir():
                return f"[error] Path is a directory: {p}", True
            raw = p.read_text(encoding="utf-8", errors="replace")
            total = len(raw)
            raw_offset = args.get("offset")
            offset = max(0, 0 if raw_offset is None else int(raw_offset))
            raw_max = args.get("max_chars")
            requested = MCP_MAX_OUTPUT_CHARS if raw_max is None else int(raw_max)
            limit = max(1, min(requested, MCP_MAX_OUTPUT_CHARS))
            if offset >= total:
                return f"[eof] offset={offset:,} is past end of file ({total:,} chars).", False
            slice_text = raw[offset : offset + limit]
            end = offset + len(slice_text)
            if end < total:
                footer = (
                    f"\n\n...[truncated: showing chars {offset:,}-{end:,} of {total:,} — "
                    f"call read_file with offset={end} or use grep/sed via run_command]..."
                )
                if len(slice_text) + len(footer) > limit and limit > len(footer) + 100:
                    end = offset + (limit - len(footer))
                    slice_text = raw[offset:end]
                    footer = (
                        f"\n\n...[truncated: showing chars {offset:,}-{end:,} of {total:,} — "
                        f"call read_file with offset={end} or use grep/sed via run_command]..."
                    )
                return slice_text + footer, False
            return slice_text, False
        except Exception as e:
            return f"[error] {e}", True

    if name == "write_file":
        try:
            p = _resolve_path(str(args["path"]))
            content = str(args.get("content", ""))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            return f"Wrote {len(content)} characters to {p}", False
        except Exception as e:
            return f"[error] {e}", True

    if name == "list_dir":
        try:
            p = _resolve_path(str(args.get("path") or WORKSPACE_DIR))
            if not p.exists():
                return f"[error] Directory not found: {p}", True
            if not p.is_dir():
                return f"[error] Path is not a directory: {p}", True
            all_items = sorted(p.iterdir(), key=lambda x: x.name)
            total_items = len(all_items)
            entries = []
            for item in all_items[:MCP_MAX_LIST_ENTRIES]:
                kind = "DIR " if item.is_dir() else "FILE"
                try:
                    size = item.stat().st_size if item.is_file() else 0
                except OSError:
                    size = 0
                entries.append(f"{kind}  {size:10d}  {item.name}")
            output = "\n".join(entries) or "(empty directory)"
            if total_items > MCP_MAX_LIST_ENTRIES:
                output += (
                    f"\n...[truncated: showing {MCP_MAX_LIST_ENTRIES} of {total_items:,} entries — "
                    f"filter with ls/find via run_command]..."
                )
            return (
                _truncate_head_tail(
                    output, MCP_MAX_OUTPUT_CHARS, "filter with ls/find via run_command"
                ),
                False,
            )
        except Exception as e:
            return f"[error] {e}", True

    return f"[error] Unknown tool: {name}", True


# ==============================================================================
# Conservative Stream Loop Breaker (Avoids False Positives on Tool Calls / Code)
# ==============================================================================
def detect_degenerate_loop(buffer: str) -> bool:
    """Returns True only if the tail repeats the exact same >=64-char chunk 4 times in a row."""
    if len(buffer) < 256:
        return False
    tail = buffer[-1600:]
    for unit_len in (64, 96, 128, 192, 256):
        if len(tail) < unit_len * 4:
            continue
        chunk = tail[-unit_len:]
        if chunk.strip() and tail.endswith(chunk * 4):
            return True
    return False


# ==============================================================================
# FastAPI App (/health, /v1/* proxy with fast & -think aliases, /mcp)
# ==============================================================================
@asynccontextmanager
async def lifespan(_app: FastAPI):
    log(
        f"Config: keepalive={SSE_KEEPALIVE_SEC:.1f}s | mcp_max_chars={MCP_MAX_OUTPUT_CHARS} | "
        f"repair_lora={USE_REPAIR_LORA} | mtp={ENABLE_MTP} | loop_breaker={ENABLE_LOOP_BREAKER} | "
        f"think_budget={THINK_HARD_BUDGET} | cloakbrowser={USE_CLOAKBROWSER}"
    )
    threading.Thread(target=bootstrap_worker, daemon=True).start()
    yield
    stop_llama_server()


app = FastAPI(title="SaladCloud Qwen4-35B-A3B Uncensored + MCP Gateway", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _check_bearer(authorization: Optional[str], expected_token: str, detail: str) -> None:
    if not expected_token:
        return
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail=detail)
    provided = authorization[7:].strip()
    if not hmac.compare_digest(provided, expected_token):
        raise HTTPException(status_code=401, detail=detail)


def verify_api_auth(authorization: Optional[str]) -> None:
    _check_bearer(authorization, API_KEY, "Invalid API_KEY")


def verify_mcp_auth(authorization: Optional[str]) -> None:
    _check_bearer(authorization, MCP_TOKEN or API_KEY, "Invalid MCP_TOKEN")


@app.get("/")
async def root() -> JSONResponse:
    return JSONResponse(
        {
            "service": "salad-qwen4-mcp",
            "ready": RUNTIME["ready"],
            "phase": RUNTIME["phase"],
            "gpu_profile": RUNTIME["gpu_profile"],
            "gpu_name": RUNTIME["gpu_name"],
            "vram_total_mib": RUNTIME["vram_total_mib"],
            "ram_total_gib": RUNTIME["ram_total_gib"],
            "disk_free_gb": RUNTIME["disk_free_gb"],
            "variant": RUNTIME["variant"],
            "gguf": os.path.basename(RUNTIME["gguf_path"]) if RUNTIME["gguf_path"] else None,
            "repair_lora": os.path.basename(RUNTIME["lora_path"]) if RUNTIME["lora_path"] else None,
            "mtp_active": RUNTIME["mtp_active"],
            "lazy_mode_active": RUNTIME["lazy_mode_active"],
            "browser_ready": RUNTIME["browser_ready"],
            "model": RUNTIME["served_model"],
            "think_model": RUNTIME["think_model"],
            "ctx": RUNTIME["chosen_ctx"],
            "sse_keepalive_sec": SSE_KEEPALIVE_SEC,
            "mcp_max_output_chars": MCP_MAX_OUTPUT_CHARS,
        }
    )


@app.get("/health")
async def health() -> JSONResponse:
    if not RUNTIME["ready"]:
        return JSONResponse(
            status_code=503,
            content={
                "status": "starting",
                "phase": RUNTIME["phase"],
                "gpu_profile": RUNTIME["gpu_profile"],
                "error": RUNTIME["error"],
            },
        )
    return JSONResponse(
        status_code=200,
        content={
            "status": "ok",
            "gpu_profile": RUNTIME["gpu_profile"],
            "gpu_name": RUNTIME["gpu_name"],
            "variant": RUNTIME["variant"],
            "model": RUNTIME["served_model"],
            "think_model": RUNTIME["think_model"],
            "ctx": RUNTIME["chosen_ctx"],
            "mtp_active": RUNTIME["mtp_active"],
            "browser_ready": RUNTIME["browser_ready"],
        },
    )


@app.get("/.well-known/{_path:path}")
async def well_known_not_found(_path: str) -> JSONResponse:
    return JSONResponse(status_code=404, content={"error": "OAuth not configured; use Bearer token."})


@app.get("/v1/models")
async def list_models(authorization: Optional[str] = Header(default=None)) -> JSONResponse:
    verify_api_auth(authorization)
    if not RUNTIME["ready"]:
        raise HTTPException(status_code=503, detail=f"Model still loading: {RUNTIME['phase']}")
    now = int(time.time())
    return JSONResponse(
        {
            "object": "list",
            "data": [
                {"id": RUNTIME["served_model"], "object": "model", "created": now, "owned_by": "salad-qwen4"},
                {"id": RUNTIME["think_model"], "object": "model", "created": now, "owned_by": "salad-qwen4"},
            ],
        }
    )


def _prepare_qwen4_payload(body: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    requested_model = str(body.get("model", ""))
    use_think = requested_model.endswith("-think")

    body["model"] = RUNTIME["served_model"]
    ctk = dict(body.get("chat_template_kwargs") or {})
    ctk.setdefault("enable_thinking", use_think)
    if use_think:
        ctk.setdefault("preserve_thinking", True)
    body["chat_template_kwargs"] = ctk

    # Apply Qwen4 model-card safe defaults when client did not specify them
    body.setdefault("repeat_penalty", 1.0)
    body.setdefault("top_k", 20)
    if use_think:
        body.setdefault("temperature", 1.0)
        body.setdefault("top_p", 0.95)
        body.setdefault("presence_penalty", 0.0)
        if THINK_HARD_BUDGET > 0:
            if THINK_HARD_BUDGET <= 1536:
                body.setdefault("reasoning_effort", "low")
            cur_max = body.get("max_tokens")
            if isinstance(cur_max, int) and cur_max <= THINK_HARD_BUDGET:
                body["max_tokens"] = THINK_HARD_BUDGET + 4096
    else:
        body.setdefault("temperature", 0.7)
        body.setdefault("top_p", 0.80)
        body.setdefault("presence_penalty", 1.5)

    if USE_LOOPGUARD_TEMPLATE and isinstance(body.get("messages"), list):
        msgs = body["messages"]
        if body.get("tools"):
            guard = (
                "When using tools, emit concise tool calls directly without repeating prior output, "
                "and keep reasoning brief so execution completes cleanly in one turn."
            )
            if msgs and isinstance(msgs[0], dict) and msgs[0].get("role") == "system":
                existing = str(msgs[0].get("content") or "")
                if guard not in existing:
                    msgs[0] = {**msgs[0], "content": (existing + "\n\n" + guard).strip()}
            else:
                body["messages"] = [{"role": "system", "content": guard}] + msgs

    return body, use_think


@app.post("/v1/chat/completions")
async def chat_completions(request: Request, authorization: Optional[str] = Header(default=None)):
    verify_api_auth(authorization)
    if not RUNTIME["ready"]:
        raise HTTPException(status_code=503, detail=f"Model still loading: {RUNTIME['phase']}")

    raw_body = await request.json()
    body, use_think = _prepare_qwen4_payload(raw_body)
    has_tools = bool(body.get("tools"))

    upstream_url = f"http://127.0.0.1:{INTERNAL_LLAMA_PORT}/v1/chat/completions"
    stream = bool(body.get("stream", False))
    timeout = httpx.Timeout(connect=10.0, read=600.0, write=60.0, pool=10.0)

    if not stream:
        t0 = time.time()
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(upstream_url, json=body)
            log(
                f"Turn done (non-stream, think={use_think}, tools={has_tools}) "
                f"http={resp.status_code} elapsed={time.time() - t0:.1f}s"
            )
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "application/json"),
            )
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Upstream llama-server error: {e}")

    async def iter_upstream():
        client = httpx.AsyncClient(timeout=timeout)
        queue: asyncio.Queue = asyncio.Queue(maxsize=64)
        sentinel = object()
        t0 = time.time()

        async def pump() -> None:
            resp: Optional[httpx.Response] = None
            text_buf = ""
            saw_content = False
            saw_reasoning = False
            saw_tool_calls = False
            finish_reason = "unknown"
            loop_tripped = False

            try:
                req = client.build_request("POST", upstream_url, json=body)
                resp = await client.send(req, stream=True)
                if resp.status_code != 200:
                    err_bytes = await resp.aread()
                    err_text = err_bytes.decode("utf-8", errors="replace")[:2000]
                    log(f"Upstream llama-server HTTP {resp.status_code}: {err_text}")
                    err_payload = {
                        "error": {
                            "message": err_text or f"Upstream HTTP {resp.status_code}",
                            "code": resp.status_code,
                        }
                    }
                    await queue.put(f"data: {json.dumps(err_payload)}\n\n".encode("utf-8"))
                    await queue.put(b"data: [DONE]\n\n")
                    return

                event_lines: List[str] = []
                async for line in resp.aiter_lines():
                    if line == "":
                        if not event_lines:
                            continue
                        raw_frame = "\n".join(event_lines)
                        event_lines.clear()

                        for el in raw_frame.splitlines():
                            if el.startswith("data: "):
                                data_str = el[6:].strip()
                                if data_str and data_str != "[DONE]":
                                    try:
                                        obj = json.loads(data_str)
                                        ch = (obj.get("choices") or [{}])[0]
                                        delta = ch.get("delta") or {}
                                        if ch.get("finish_reason"):
                                            finish_reason = str(ch["finish_reason"])
                                        if delta.get("tool_calls"):
                                            saw_tool_calls = True
                                        if delta.get("reasoning_content"):
                                            saw_reasoning = True
                                            text_buf = (text_buf + str(delta["reasoning_content"]))[-2000:]
                                        if delta.get("content"):
                                            saw_content = True
                                            text_buf = (text_buf + str(delta["content"]))[-2000:]
                                    except Exception:
                                        pass

                        await queue.put((raw_frame + "\n\n").encode("utf-8"))

                        if ENABLE_LOOP_BREAKER and not saw_tool_calls and detect_degenerate_loop(text_buf):
                            loop_tripped = True
                            finish_reason = "loop_breaker"
                            log("[LOOP_BREAKER] Degenerate repetition detected; terminating stream cleanly.")
                            stop_chunk = {
                                "id": f"chatcmpl-loop-{uuid.uuid4().hex[:8]}",
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": RUNTIME["served_model"],
                                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            }
                            await queue.put(f"data: {json.dumps(stop_chunk)}\n\n".encode("utf-8"))
                            await queue.put(b"data: [DONE]\n\n")
                            return
                    else:
                        event_lines.append(line)

                if event_lines:
                    await queue.put(("\n".join(event_lines) + "\n\n").encode("utf-8"))
            except asyncio.CancelledError:
                finish_reason = "client_cancelled"
                raise
            except Exception as e:
                finish_reason = "stream_error"
                log(f"Upstream llama-server stream error: {e}")
                err_payload = {
                    "error": {"message": f"Upstream llama-server error: {e}", "type": "upstream_error"}
                }
                await queue.put(f"data: {json.dumps(err_payload)}\n\n".encode("utf-8"))
                await queue.put(b"data: [DONE]\n\n")
            finally:
                log(
                    f"Turn done (think={use_think}, tools={has_tools}) "
                    f"finish={finish_reason} content={saw_content} reasoning={saw_reasoning} "
                    f"tool_calls={saw_tool_calls} loop_breaker={loop_tripped} "
                    f"elapsed={time.time() - t0:.1f}s"
                )
                if resp is not None:
                    await resp.aclose()
                await client.aclose()
                while True:
                    try:
                        queue.put_nowait(sentinel)
                        break
                    except asyncio.QueueFull:
                        try:
                            queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break

        pump_task = asyncio.create_task(pump())
        try:
            while True:
                if SSE_KEEPALIVE_SEC > 0:
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=SSE_KEEPALIVE_SEC)
                    except asyncio.TimeoutError:
                        if await request.is_disconnected():
                            break
                        yield b": keepalive\n\n"
                        continue
                else:
                    item = await queue.get()

                if item is sentinel:
                    break
                yield item
        finally:
            if not pump_task.done():
                pump_task.cancel()
            try:
                await pump_task
            except asyncio.CancelledError:
                pass

    return StreamingResponse(
        iter_upstream(),
        status_code=200,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


async def _handle_jsonrpc(msg: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not isinstance(msg, dict):
        return (
            {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}},
            None,
        )

    method = msg.get("method")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    if msg_id is None or (isinstance(method, str) and method.startswith("notifications/")):
        return None, None

    if method == "initialize":
        client_ver = params.get("protocolVersion") or "2025-03-26"
        return (
            {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": client_ver,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "salad-qwen4-mcp", "version": "2.0.0"},
                },
            },
            str(uuid.uuid4()),
        )

    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}, None

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": MCP_TOOLS}}, None

    if method == "tools/call":
        tool_name = str(params.get("name", ""))
        tool_args = params.get("arguments") or {}
        output, is_err = await asyncio.to_thread(execute_mcp_tool, tool_name, tool_args)
        return (
            {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": output}],
                    "isError": is_err,
                },
            },
            None,
        )

    return (
        {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        },
        None,
    )


@app.get("/mcp")
async def mcp_get(authorization: Optional[str] = Header(default=None)) -> Response:
    verify_mcp_auth(authorization)
    return Response(status_code=405, headers={"Allow": "POST, DELETE, OPTIONS"})


@app.delete("/mcp")
async def mcp_delete(authorization: Optional[str] = Header(default=None)) -> Response:
    verify_mcp_auth(authorization)
    return Response(status_code=204)


@app.post("/mcp")
async def mcp_post(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    mcp_session_id: Optional[str] = Header(default=None, alias="Mcp-Session-Id"),
) -> Response:
    verify_mcp_auth(authorization)
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
        )

    headers: Dict[str, str] = {}
    if isinstance(payload, list):
        responses = []
        for item in payload:
            res, new_sid = await _handle_jsonrpc(item)
            if new_sid and not mcp_session_id:
                headers["Mcp-Session-Id"] = new_sid
            if res is not None:
                responses.append(res)
        if not responses:
            return Response(status_code=202, headers=headers)
        return JSONResponse(content=responses, headers=headers)

    res, new_sid = await _handle_jsonrpc(payload)
    if new_sid and not mcp_session_id:
        headers["Mcp-Session-Id"] = new_sid
    if res is None:
        return Response(status_code=202, headers=headers)
    return JSONResponse(content=res, headers=headers)


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
