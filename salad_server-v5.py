#!/usr/bin/env python3
"""salad_server.py — Lean AI Gateway + Mobile /chat Web UI (OpenRouter & Local Qwen4) + Tools + Cloudflare Tunnel (v3.0).

Clean, AI-only SaladCloud server (Blender / animation-skills removed):
- Built-in mobile-friendly `/chat` Web UI for iPhone Safari (dark mode, streaming, collapsible tool cards, persistent sessions)
- Direct OpenRouter API integration (`OPENROUTER_API_KEY`, live model picker, reasoning display, error handling)
- `SKIP_LOCAL_LLM=true` mode: skips 28 GB GGUF download & llama-server so container boots in seconds
- Optional local `AtomicChat/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF` (when `SKIP_LOCAL_LLM=false`)
- Server-side agentic tool loop with hard `MAX_TOOL_ROUNDS_PER_TURN` cap (default 8) so tool calls never hang or runaway
- 1-tap & auto **Compress Chat** (`/api/chat/compress`) to keep context compact and fast
- Full container tools (`run_command`, `start_job`, `check_job`, `stop_job`, `list_jobs`, `read_file`, `write_file`, `list_dir`, `get_download_url`, optional `browse_url` via CloakBrowser)
- Token-protected `/files` & `/files/{path}` preview/download routes
- Built-in Cloudflare Tunnel (`cloudflared`) supervisor with auto `[::1]` / `127.0.0.1` origin probing
"""

import asyncio
import hmac
import html as html_lib
import json
import mimetypes
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import httpx
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse


# ==============================================================================
# Configuration (SaladCloud Environment Variables)
# ==============================================================================
def env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def env_float(names: Tuple[str, ...], default: float) -> float:
    for name in names:
        raw = os.getenv(name)
        if raw is not None and raw.strip() != "":
            return float(raw.strip())
    return default


HOST = os.getenv("HOST", "::")
PORT = int(os.getenv("PORT", "8080"))
INTERNAL_LLAMA_PORT = int(os.getenv("INTERNAL_LLAMA_PORT", "8081"))

API_KEY = os.getenv("API_KEY", "").strip()
MCP_TOKEN = os.getenv("MCP_TOKEN", "").strip()
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "").strip().rstrip("/")

# OpenRouter & Local LLM Mode
SKIP_LOCAL_LLM = env_bool("SKIP_LOCAL_LLM", False)
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip().rstrip("/")
OPENROUTER_DEFAULT_MODEL = os.getenv("OPENROUTER_DEFAULT_MODEL", "qwen/qwen3-coder").strip()
OPENROUTER_SUMMARY_MODEL = os.getenv("OPENROUTER_SUMMARY_MODEL", "").strip()
OPENROUTER_SITE_TITLE = os.getenv("OPENROUTER_SITE_TITLE", "Salad AI Chat").strip()

# Agent Loop & Chat Compression Defaults
MAX_TOOL_ROUNDS_PER_TURN = max(1, min(30, int(os.getenv("MAX_TOOL_ROUNDS_PER_TURN", "8"))))
AUTO_COMPRESS_TOKENS = max(8000, int(os.getenv("AUTO_COMPRESS_TOKENS", "60000")))
COMPRESS_KEEP_RECENT = max(2, int(os.getenv("COMPRESS_KEEP_RECENT", "4")))
DEFAULT_SYSTEM_PROMPT = os.getenv(
    "DEFAULT_SYSTEM_PROMPT",
    (
        "You are an expert AI coding and Linux workspace assistant running inside a cloud container "
        "with workspace root `/workspace`. You have tools to run shell commands, manage long background "
        "jobs (`start_job`/`check_job`), read/write files, browse URLs, and generate `/files` download links.\n"
        "- Use concise, targeted commands (grep/sed/head/tail) instead of dumping huge files.\n"
        "- Use `start_job` + `check_job` for any command that may take longer than 45 seconds.\n"
        "- Whenever you create an output file for the user, call `get_download_url` and share the link.\n"
        "- Work cleanly in focused batches; if you hit the tool-round cap, summarize progress and next steps."
    ),
).strip()

# Optional Local Qwen4 GGUF Settings (used only when SKIP_LOCAL_LLM=false)
HF_REPO = os.getenv("HF_REPO", "AtomicChat/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF").strip()
RAW_VARIANT = os.getenv("VARIANT", "auto").strip()
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "qwen4-35b-a3b").strip()
THINK_ALIAS = f"{MODEL_ALIAS}-think"

USE_REPAIR_LORA = env_bool("USE_REPAIR_LORA", True)
REPAIR_LORA_FILE = os.getenv(
    "REPAIR_LORA_FILE", "Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf"
).strip()
ENABLE_MTP = env_bool("ENABLE_MTP", False)
MTP_DRAFT_MAX = max(1, int(os.getenv("MTP_DRAFT_MAX", "2")))
CLEAN_OLD_MODELS = env_bool("CLEAN_OLD_MODELS", True)
ENABLE_LOOP_BREAKER = env_bool("ENABLE_LOOP_BREAKER", False)
USE_LOOPGUARD_TEMPLATE = env_bool("USE_LOOPGUARD_TEMPLATE", False)
FORCE_REPEAT_PENALTY_ONE = env_bool("FORCE_REPEAT_PENALTY_ONE", True)

# Workspace Tools & Optional CloakBrowser
ENABLE_WORKSPACE_MCP = env_bool("ENABLE_WORKSPACE_MCP", True)
USE_CLOAKBROWSER = env_bool("USE_CLOAKBROWSER", True)
CLOAKBROWSER_LICENSE_KEY = os.getenv("CLOAKBROWSER_LICENSE_KEY", "").strip()
CLOAKBROWSER_HUMANIZE = env_bool("CLOAKBROWSER_HUMANIZE", True)
CLOAKBROWSER_GEOIP = env_bool("CLOAKBROWSER_GEOIP", False)
INSTALL_BROWSER = env_bool("INSTALL_BROWSER", True)

# Cloudflare Tunnel (bypasses SaladCloud Gateway socket resets / errno 54)
ENABLE_CLOUDFLARED = env_bool("ENABLE_CLOUDFLARED", True)
CLOUDFLARE_TUNNEL_TOKEN = os.getenv("CLOUDFLARE_TUNNEL_TOKEN", "").strip()
CLOUDFLARED_PROTOCOL = os.getenv("CLOUDFLARED_PROTOCOL", "http2").strip().lower()
CLOUDFLARED_BIN_URL = os.getenv("CLOUDFLARED_BIN_URL", "").strip()
CLOUDFLARED_ORIGIN_URL = os.getenv("CLOUDFLARED_ORIGIN_URL", "").strip()

# Timeouts & Limits
THINK_HARD_BUDGET = max(0, int(os.getenv("THINK_HARD_BUDGET", "1024")))
SSE_KEEPALIVE_SEC = env_float(("KEEPALIVE_INTERVAL", "SSE_KEEPALIVE_SEC"), 8.0)
SSE_QUEUE_MAXSIZE = max(64, int(os.getenv("SSE_QUEUE_MAXSIZE", "512")))
UPSTREAM_READ_TIMEOUT = env_float(("UPSTREAM_READ_TIMEOUT",), 180.0)
UVICORN_KEEPALIVE_SEC = max(15, int(os.getenv("UVICORN_KEEPALIVE_SEC", "120")))
MIN_FREE_VRAM_MIB = int(os.getenv("MIN_FREE_VRAM_MIB", "600"))

AUTO_REALLOCATE = env_bool("AUTO_REALLOCATE", True)
MIN_DOWNLOAD_MBPS = float(os.getenv("MIN_DOWNLOAD_MBPS", "15.0"))
MCP_MAX_OUTPUT_CHARS = max(512, int(os.getenv("MCP_MAX_OUTPUT_CHARS", "8000")))
MCP_MAX_LIST_ENTRIES = max(10, int(os.getenv("MCP_MAX_LIST_ENTRIES", "200")))
MAX_JOB_TIMEOUT_SEC = max(60, int(os.getenv("MAX_JOB_TIMEOUT_SEC", "3600")))
DEFAULT_JOB_TIMEOUT_SEC = min(
    MAX_JOB_TIMEOUT_SEC, max(60, int(os.getenv("DEFAULT_JOB_TIMEOUT_SEC", "1800")))
)

_RAW_CTX = os.getenv("CTX_CANDIDATES", "").strip()
CTX_OVERRIDE: Optional[List[int]] = (
    [int(x.strip()) for x in _RAW_CTX.split(",") if x.strip()]
    if _RAW_CTX
    else None
)

MODEL_CACHE_DIR = Path(os.getenv("MODEL_CACHE_DIR", "/tmp/models"))
WORKSPACE_DIR = Path(os.getenv("WORKSPACE_DIR", "/workspace"))
SESSIONS_DIR = Path(os.getenv("SESSIONS_DIR", str(WORKSPACE_DIR / ".chat_sessions")))
JOBS_DIR = Path(os.getenv("JOBS_DIR", "/tmp/jobs"))
LLAMA_LOG_PATH = Path("/tmp/llama_server.log")
CLOUDFLARED_LOG_PATH = Path("/tmp/cloudflared.log")

SYS_INSTALL_LOCK = threading.Lock()
JOBS_LOCK = threading.Lock()
SESSIONS_LOCK = threading.Lock()
JOBS: Dict[str, Dict[str, Any]] = {}
TUNNEL_STOP_EVENT = threading.Event()
MODELS_CACHE: Dict[str, Any] = {"ts": 0.0, "models": []}

RUNTIME: Dict[str, Any] = {
    "ready": False,
    "local_llm_ready": False,
    "skip_local_llm": SKIP_LOCAL_LLM,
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
    "openrouter_key_set": bool(OPENROUTER_API_KEY),
    "openrouter_default_model": OPENROUTER_DEFAULT_MODEL,
    "detected_base_url": PUBLIC_BASE_URL,
    "served_model": MODEL_ALIAS,
    "think_model": THINK_ALIAS,
    "tunnel_enabled": ENABLE_CLOUDFLARED,
    "tunnel_mode": ("named" if CLOUDFLARE_TUNNEL_TOKEN else "quick") if ENABLE_CLOUDFLARED else "disabled",
    "tunnel_ready": False,
    "tunnel_phase": "disabled" if not ENABLE_CLOUDFLARED else "pending",
    "tunnel_url": PUBLIC_BASE_URL if (ENABLE_CLOUDFLARED and CLOUDFLARE_TUNNEL_TOKEN and PUBLIC_BASE_URL) else None,
    "tunnel_error": None,
    "tunnel_proc": None,
    "llama_proc": None,
    "llama_log_fh": None,
}

WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
JOBS_DIR.mkdir(parents=True, exist_ok=True)

mimetypes.add_type("video/mp4", ".mp4")
mimetypes.add_type("video/webm", ".webm")
mimetypes.add_type("image/png", ".png")
mimetypes.add_type("image/jpeg", ".jpg")
mimetypes.add_type("image/webp", ".webp")
mimetypes.add_type("audio/mpeg", ".mp3")
mimetypes.add_type("audio/wav", ".wav")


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


def _read_tail_chars(path: Path, max_chars: int) -> str:
    if not path.exists():
        return "(no log output yet)"
    try:
        size = path.stat().st_size
        read_bytes = min(size, max(max_chars * 4, 4096))
        with open(path, "rb") as fh:
            if size > read_bytes:
                fh.seek(size - read_bytes)
            raw = fh.read().decode("utf-8", errors="replace")
        if len(raw) > max_chars:
            omitted = size - len(raw[-max_chars:].encode("utf-8", errors="ignore"))
            return (
                f"...[showing tail of log (~{max(0, omitted):,} earlier bytes omitted)]...\n"
                + raw[-max_chars:]
            )
        return raw
    except Exception as e:
        return f"(failed to read job log: {e})"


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
            return "none", 0, 0, 0
        name = valid[0][0]
        used = sum(int(r[1]) for r in valid)
        free = min(int(r[2]) for r in valid)
        total = sum(int(r[3]) for r in valid)
        return name, used, free, total
    except Exception:
        return "none (CPU container)", 0, 0, 0


def system_ram_gib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except Exception:
        pass
    return 0.0


def disk_free_gb(path: Path) -> float:
    try:
        return shutil.disk_usage(path).free / 1e9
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


def trigger_salad_reallocate(reason: str) -> bool:
    """Calls SaladCloud IMDS to request a new host. Never exits on HTTP 500."""
    log(f"TRIGGERING SALAD REALLOCATE: {reason}")
    try:
        req = urllib.request.Request(
            "http://169.254.169.254/v1/reallocate",
            data=json.dumps({"reason": reason}).encode("utf-8"),
            headers={"Metadata": "true", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            log(f"IMDS reallocate accepted: HTTP {resp.status}")
            return True
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        log(f"IMDS reallocate failed (HTTP {e.code}): {detail or e.reason} — continuing download.")
        return False
    except Exception as e:
        log(f"IMDS reallocate failed: {e} — continuing download.")
        return False


# ==============================================================================
# Hugging Face Model & Repair LoRA Download (Skipped when SKIP_LOCAL_LLM=true)
# ==============================================================================
def fetch_hf_repo_files(repo_id: str) -> List[str]:
    api_url = f"https://huggingface.co/api/models/{repo_id}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "salad-ai-server/3.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        meta = json.loads(resp.read().decode("utf-8"))
    return [s["rfilename"] for s in meta.get("siblings", []) if s.get("rfilename")]


def resolve_hf_model_and_lora(repo_id: str, variant: str) -> Tuple[str, Optional[str]]:
    files = fetch_hf_repo_files(repo_id)
    return match_qwen4_files(files, variant)


def match_qwen4_files(files: List[str], variant: str) -> Tuple[str, Optional[str]]:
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
        raise RuntimeError("No model .gguf files found in repository.")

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
        log(f"WARNING: Variant '{variant}' not matched; falling back to IQ3_S or first GGUF.")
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
            url, method="HEAD", headers={"User-Agent": "salad-ai-server/3.0"}
        )
        with urllib.request.urlopen(head_req, timeout=20) as hresp:
            total_bytes = int(hresp.headers.get("Content-Length", "0"))
    except Exception:
        pass

    if dest.exists() and total_bytes > 0 and dest.stat().st_size == total_bytes:
        log(f"Using cached file: {dest.name} ({total_bytes / 1e9:.2f} GB)")
        return dest

    set_phase(f"Downloading {dest.name} ({total_bytes / 1e9:.2f} GB)...")
    req = urllib.request.Request(url, headers={"User-Agent": "salad-ai-server/3.0"})
    start_ts = time.time()
    last_log_ts = start_ts
    downloaded = 0
    reallocate_attempted = False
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
                    and not reallocate_attempted
                    and elapsed >= 35.0
                    and not nearly_done
                    and mb_s < MIN_DOWNLOAD_MBPS
                ):
                    reallocate_attempted = True
                    if trigger_salad_reallocate(
                        f"Slow download speed ({mb_s:.1f} MB/s < {MIN_DOWNLOAD_MBPS:.1f} MB/s)"
                    ):
                        raise RuntimeError("Reallocation requested due to slow download speed.")

    tmp_dest.replace(dest)
    total_elapsed = max(time.time() - start_ts, 0.1)
    avg_mb_s = (downloaded / 1_000_000) / total_elapsed
    log(f"Download complete: {dest.name} in {total_elapsed:.1f}s (avg {avg_mb_s:.1f} MB/s)")
    return dest


# ==============================================================================
# Optional CloakBrowser Background Installer
# ==============================================================================
def _pip_install(packages: List[str], timeout: int = 360) -> None:
    cmd = [sys.executable, "-m", "pip", "install", "--break-system-packages", "-q"] + packages
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        cmd = [sys.executable, "-m", "pip", "install", "-q"] + packages
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip()[:500] or f"pip exit {res.returncode}")


def _cmd_first_line(cmd: List[str], timeout: int = 10) -> Optional[str]:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if res.returncode == 0:
            out = (res.stdout or res.stderr or "").strip().splitlines()
            return out[0].strip() if out else ""
    except Exception:
        pass
    return None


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
        with SYS_INSTALL_LOCK:
            _pip_install([pkg], timeout=300)
            subprocess.run(
                [
                    "bash",
                    "-c",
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
        log(f"CloakBrowser install failed (AI chat + workspace tools still active): {e}")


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
                "page text truncated to prevent context overflow",
            )
            return header + body, False
        finally:
            browser.close()
    except Exception as e:
        return f"[error] CloakBrowser failed: {e}", True


# ==============================================================================
# Cloudflare Tunnel (cloudflared) — Zero-Config Quick Tunnel or Named Tunnel
# ==============================================================================
TRYCLOUDFLARE_URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com", re.IGNORECASE)


def _cloudflared_download_url() -> str:
    if CLOUDFLARED_BIN_URL:
        return CLOUDFLARED_BIN_URL
    machine = platform.machine().lower()
    arch = "arm64" if machine in ("aarch64", "arm64") else "amd64"
    return f"https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-{arch}"


def _ensure_cloudflared_bin() -> str:
    existing = shutil.which("cloudflared")
    if existing and os.access(existing, os.X_OK):
        return existing
    target = Path("/usr/local/bin/cloudflared")
    if target.is_file() and os.access(target, os.X_OK):
        return str(target)

    url = _cloudflared_download_url()
    part = Path("/tmp/cloudflared.part")
    RUNTIME["tunnel_phase"] = "downloading_binary"
    log(f"cloudflared: downloading binary from {url} ...")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) salad-ai-server/3.0"},
    )
    with urllib.request.urlopen(req, timeout=90) as resp, open(part, "wb") as out:
        if getattr(resp, "status", 200) != 200:
            raise RuntimeError(f"HTTP {resp.status} downloading cloudflared")
        shutil.copyfileobj(resp, out, length=2 * 1024 * 1024)

    size = part.stat().st_size
    if size < 5_000_000:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded cloudflared binary too small ({size} bytes)")

    os.chmod(part, 0o755)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(part), str(target))
    ver = _cmd_first_line([str(target), "--version"]) or "unknown"
    log(f"cloudflared: installed at {target} ({ver})")
    return str(target)


def _resolve_cloudflared_origin() -> str:
    """Detects whether Uvicorn is reachable on [::1] or 127.0.0.1 (fixes IPv6-only 502 Bad Gateway)."""
    if CLOUDFLARED_ORIGIN_URL:
        return CLOUDFLARED_ORIGIN_URL

    probes = (
        [
            (socket.AF_INET6, "::1", f"http://[::1]:{PORT}"),
            (socket.AF_INET, "127.0.0.1", f"http://127.0.0.1:{PORT}"),
        ]
        if ":" in HOST
        else [
            (socket.AF_INET, "127.0.0.1", f"http://127.0.0.1:{PORT}"),
            (socket.AF_INET6, "::1", f"http://[::1]:{PORT}"),
        ]
    )
    for family, addr, url in probes:
        try:
            with socket.socket(family, socket.SOCK_STREAM) as s:
                s.settimeout(1.5)
                s.connect((addr, PORT))
                return url
        except OSError:
            continue
    return probes[0][2]


def _build_cloudflared_cmd(cf_bin: str, origin_url: Optional[str] = None) -> List[str]:
    cmd = [cf_bin, "tunnel", "--no-autoupdate"]
    if CLOUDFLARED_PROTOCOL in ("http2", "quic", "auto"):
        cmd.extend(["--protocol", CLOUDFLARED_PROTOCOL])
    if CLOUDFLARE_TUNNEL_TOKEN:
        cmd.extend(["run", "--token", CLOUDFLARE_TUNNEL_TOKEN])
    else:
        cmd.extend(["--url", origin_url or _resolve_cloudflared_origin()])
    return cmd


def stop_cloudflared() -> None:
    TUNNEL_STOP_EVENT.set()
    proc = RUNTIME.get("tunnel_proc")
    if proc and proc.poll() is None:
        _kill_proc_group(proc)
    RUNTIME["tunnel_proc"] = None
    RUNTIME["tunnel_ready"] = False
    if ENABLE_CLOUDFLARED:
        RUNTIME["tunnel_phase"] = "stopped"


def run_cloudflared_supervisor() -> None:
    if not ENABLE_CLOUDFLARED:
        RUNTIME["tunnel_phase"] = "disabled"
        return

    if TUNNEL_STOP_EVENT.wait(1.5):
        return

    backoff = 5.0
    while not TUNNEL_STOP_EVENT.is_set():
        proc: Optional[subprocess.Popen] = None
        try:
            cf_bin = _ensure_cloudflared_bin()
            origin_url = _resolve_cloudflared_origin()
            cmd = _build_cloudflared_cmd(cf_bin, origin_url=origin_url)
            mode = "named" if CLOUDFLARE_TUNNEL_TOKEN else "quick"
            RUNTIME["tunnel_mode"] = mode
            RUNTIME["tunnel_error"] = None
            RUNTIME["tunnel_ready"] = False
            if mode == "quick":
                RUNTIME["tunnel_url"] = None
            RUNTIME["tunnel_phase"] = "connecting"

            log(
                f"cloudflared: starting {mode} tunnel (protocol={CLOUDFLARED_PROTOCOL}, "
                f"origin={origin_url})..."
            )
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            RUNTIME["tunnel_proc"] = proc

            last_err_line = ""
            with open(CLOUDFLARED_LOG_PATH, "a", encoding="utf-8", buffering=1) as log_fh:
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line = raw_line.rstrip("\r\n")
                    if not line:
                        continue
                    try:
                        log_fh.write(line + "\n")
                    except Exception:
                        pass

                    low = line.lower()
                    if "err" in low or "fail" in low:
                        last_err_line = line[:300]

                    if mode == "quick" and not RUNTIME["tunnel_url"]:
                        m = TRYCLOUDFLARE_URL_RE.search(line)
                        if m:
                            t_url = m.group(0).rstrip("/")
                            RUNTIME["tunnel_url"] = t_url
                            RUNTIME["tunnel_ready"] = True
                            RUNTIME["tunnel_phase"] = "ready"
                            backoff = 5.0
                            log(
                                "\n"
                                "================================================================\n"
                                f"CLOUDFLARED_URL={t_url}\n"
                                f"  Safari Chat UI : {t_url}/chat?token=<MCP_TOKEN>\n"
                                f"  Safari Files   : {t_url}/files?html=1&token=<MCP_TOKEN>\n"
                                f"  Health Check   : {t_url}/health\n"
                                "================================================================"
                            )
                    elif mode == "named" and not RUNTIME["tunnel_ready"]:
                        if "registered tunnel connection" in low:
                            RUNTIME["tunnel_ready"] = True
                            RUNTIME["tunnel_phase"] = "ready"
                            backoff = 5.0
                            if PUBLIC_BASE_URL:
                                RUNTIME["tunnel_url"] = PUBLIC_BASE_URL
                            log(
                                "cloudflared: named tunnel CONNECTED"
                                + (f" ({PUBLIC_BASE_URL})" if PUBLIC_BASE_URL else "")
                            )

            rc = proc.wait(timeout=5)
            RUNTIME["tunnel_proc"] = None
            RUNTIME["tunnel_ready"] = False
            if TUNNEL_STOP_EVENT.is_set():
                break
            RUNTIME["tunnel_phase"] = "restarting"
            RUNTIME["tunnel_error"] = last_err_line or f"cloudflared exited with code {rc}"
            log(
                f"cloudflared: exited (rc={rc}): {RUNTIME['tunnel_error']} — "
                f"restarting in {backoff:.0f}s..."
            )
        except Exception as e:
            RUNTIME["tunnel_ready"] = False
            RUNTIME["tunnel_phase"] = "restarting"
            RUNTIME["tunnel_error"] = str(e)
            log(f"cloudflared: error ({e}) — retrying in {backoff:.0f}s...")
            if proc and proc.poll() is None:
                _kill_proc_group(proc)
            RUNTIME["tunnel_proc"] = None

        if TUNNEL_STOP_EVENT.wait(backoff):
            break
        backoff = min(backoff * 1.5, 30.0)


# ==============================================================================
# Async Background Jobs Engine (Bypasses Gateway Timeouts)
# ==============================================================================
def _kill_proc_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=3)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def _watch_job(job_id: str, proc: subprocess.Popen, log_fh: Any, timeout: int) -> None:
    try:
        try:
            rc = proc.wait(timeout=timeout)
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                if job and job["status"] == "running":
                    job["exit_code"] = rc
                    job["status"] = "completed" if rc == 0 else "failed"
                    job["finished_at"] = time.time()
        except subprocess.TimeoutExpired:
            _kill_proc_group(proc)
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                if job and job["status"] == "running":
                    job["exit_code"] = -9
                    job["status"] = "timed_out"
                    job["finished_at"] = time.time()
            try:
                log_fh.write(f"\n[job timed out after {timeout}s and was terminated]\n")
                log_fh.flush()
            except Exception:
                pass
    finally:
        try:
            log_fh.close()
        except Exception:
            pass
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if job:
                log(
                    f"JOB done id={job_id} status={job['status']} exit={job['exit_code']} "
                    f"elapsed={((job['finished_at'] or time.time()) - job['started_at']):.1f}s"
                )


def start_async_job(command: str, cwd: Optional[str], timeout: Optional[int]) -> Tuple[str, bool]:
    if not command.strip():
        return "[error] command is required", True
    work_dir = str(cwd or WORKSPACE_DIR)
    if not os.path.isdir(work_dir):
        return f"[error] Working directory does not exist: {work_dir}", True

    eff_timeout = (
        DEFAULT_JOB_TIMEOUT_SEC
        if timeout is None
        else max(10, min(int(timeout), MAX_JOB_TIMEOUT_SEC))
    )
    job_id = uuid.uuid4().hex[:8]
    log_path = JOBS_DIR / f"{job_id}.log"

    try:
        log_fh = open(log_path, "w", encoding="utf-8", buffering=1)
        proc = subprocess.Popen(
            ["bash", "-c", command],
            cwd=work_dir,
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
    except Exception as e:
        return f"[error] Failed to start job: {e}", True

    now = time.time()
    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "command": command,
            "cwd": work_dir,
            "pid": proc.pid,
            "proc": proc,
            "log_path": str(log_path),
            "timeout": eff_timeout,
            "status": "running",
            "exit_code": None,
            "started_at": now,
            "finished_at": None,
        }

    threading.Thread(
        target=_watch_job, args=(job_id, proc, log_fh, eff_timeout), daemon=True
    ).start()
    log(f"JOB start id={job_id} pid={proc.pid} timeout={eff_timeout}s cmd={command[:80]!r}")
    return (
        json.dumps(
            {
                "job_id": job_id,
                "pid": proc.pid,
                "status": "running",
                "cwd": work_dir,
                "timeout_sec": eff_timeout,
                "log_path": str(log_path),
                "next_step": f"Poll with check_job(job_id='{job_id}') until status != 'running'.",
            },
            indent=2,
        ),
        False,
    )


def check_async_job(job_id: str, tail_chars: Optional[int] = None) -> Tuple[str, bool]:
    jid = str(job_id or "").strip()
    with JOBS_LOCK:
        job = JOBS.get(jid)
        if not job:
            return f"[error] Unknown job_id: {jid}", True
        snap = {k: v for k, v in job.items() if k != "proc"}

    elapsed = round((snap["finished_at"] or time.time()) - snap["started_at"], 1)
    log_path = Path(snap["log_path"])
    log_bytes = log_path.stat().st_size if log_path.exists() else 0
    requested_tail = (
        5000
        if tail_chars is None
        else max(256, min(int(tail_chars), MCP_MAX_OUTPUT_CHARS - 600))
    )
    tail = _read_tail_chars(log_path, requested_tail)

    header = (
        f"[job_id={snap['job_id']} status={snap['status']} exit_code={snap['exit_code']} "
        f"elapsed={elapsed}s log_bytes={log_bytes:,}]\n"
    )
    body = _truncate_head_tail(
        tail.strip() or "(no output yet)",
        max(300, MCP_MAX_OUTPUT_CHARS - len(header)),
        "pass a smaller tail_chars or inspect log_path",
    )
    return header + body, (snap["status"] in ("failed", "timed_out"))


def stop_async_job(job_id: str) -> Tuple[str, bool]:
    jid = str(job_id or "").strip()
    with JOBS_LOCK:
        job = JOBS.get(jid)
        if not job:
            return f"[error] Unknown job_id: {jid}", True
        if job["status"] != "running":
            return f"Job {jid} is already '{job['status']}' (exit_code={job['exit_code']}).", False
        proc = job["proc"]
        job["status"] = "stopped"
        job["exit_code"] = -15
        job["finished_at"] = time.time()

    _kill_proc_group(proc)
    log(f"JOB stopped id={jid}")
    return f"Stopped job {jid}.", False


def list_async_jobs() -> Tuple[str, bool]:
    with JOBS_LOCK:
        if not JOBS:
            return "(no background jobs started yet)", False
        rows = []
        now = time.time()
        for j in sorted(JOBS.values(), key=lambda x: x["started_at"], reverse=True)[:50]:
            elapsed = round((j["finished_at"] or now) - j["started_at"], 1)
            cmd_preview = j["command"].replace("\n", " ")[:90]
            rows.append(
                f"{j['job_id']}  {j['status']:<10}  exit={str(j['exit_code']):<4}  "
                f"{elapsed:6.1f}s  {cmd_preview}"
            )
    return "\n".join(rows), False


def stop_all_jobs() -> None:
    with JOBS_LOCK:
        procs = [j["proc"] for j in JOBS.values() if j["status"] == "running" and j.get("proc")]
    for proc in procs:
        _kill_proc_group(proc)


# ==============================================================================
# Optional Local llama-server Launcher (Skipped when SKIP_LOCAL_LLM=true)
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
    RUNTIME["local_llm_ready"] = False

    fh = RUNTIME.get("llama_log_fh")
    if fh is not None:
        try:
            fh.close()
        except Exception:
            pass
    RUNTIME["llama_log_fh"] = None


def should_use_lazy_mode(ram_gib: float, gguf_path: Path) -> bool:
    if ram_gib <= 0:
        return True
    gguf_gib = gguf_path.stat().st_size / (1024 ** 3) if gguf_path.exists() else 28.0
    return ram_gib < max(36.0, gguf_gib + 12.0)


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
        "--parallel", "1",
    ]

    if "--flash-attn" in help_text:
        cmd.extend(["--flash-attn", "on"])

    if lora_path is not None and lora_path.exists():
        cmd.extend(["--lora", str(lora_path)])

    use_lazy = should_use_lazy_mode(ram_gib, gguf_path)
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

        RUNTIME["gpu_name"] = gpu_name
        RUNTIME["vram_total_mib"] = total_mib
        RUNTIME["ram_total_gib"] = round(ram_gib, 1)
        RUNTIME["disk_free_gb"] = round(free_gb, 1)

        log(
            f"Hardware: {gpu_name} (VRAM {free_mib}/{total_mib} MiB free) | "
            f"RAM={ram_gib:.1f} GiB | DiskFree={free_gb:.1f} GB"
        )

        if USE_CLOAKBROWSER:
            threading.Thread(target=ensure_cloakbrowser_ready, daemon=True).start()

        if SKIP_LOCAL_LLM:
            RUNTIME["gpu_profile"] = "openrouter-only"
            RUNTIME["local_llm_ready"] = False
            RUNTIME["ready"] = True
            set_phase("ready (SKIP_LOCAL_LLM=true — OpenRouter mode)")
            return

        profile = select_gpu_profile(gpu_name, total_mib, free_gb)
        candidates = list(CTX_OVERRIDE) if CTX_OVERRIDE else list(profile["ctx_candidates"])
        effective_variant = (
            profile["default_variant"]
            if (not RAW_VARIANT or RAW_VARIANT.lower() == "auto")
            else RAW_VARIANT
        )

        RUNTIME["gpu_profile"] = profile["profile"]
        RUNTIME["variant"] = effective_variant

        log(
            f"Profile={profile['profile']} | repo={HF_REPO} | variant={effective_variant} | "
            f"ctx_ladder={candidates} | min_free_vram={MIN_FREE_VRAM_MIB} MiB"
        )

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
                        f"llama-server healthy at CTX={ctx:,} (MTP={RUNTIME['mtp_active']}, "
                        f"LAZY={RUNTIME['lazy_mode_active']}) | "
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
                    RUNTIME["local_llm_ready"] = True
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
        RUNTIME["local_llm_ready"] = False
        RUNTIME["error"] = str(e)
        if OPENROUTER_API_KEY:
            RUNTIME["ready"] = True
            set_phase("ready (local LLM failed; OpenRouter active)")
        else:
            RUNTIME["ready"] = False
            set_phase("failed")
        log(f"BOOTSTRAP NOTE: {e}")


# ==============================================================================
# Workspace File Helpers & Tools
# ==============================================================================
def _resolve_path(raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (WORKSPACE_DIR / p)


def _resolve_workspace_safe(raw_path: str) -> Tuple[Path, str]:
    """Resolves a path strictly inside WORKSPACE_DIR; raises HTTPException(403) on escape."""
    ws_root = WORKSPACE_DIR.resolve()
    cleaned = str(raw_path or "").strip()
    if cleaned.startswith("/workspace/"):
        candidate = (ws_root / cleaned[len("/workspace/"):]).resolve()
    elif cleaned == "/workspace" or cleaned == "":
        candidate = ws_root
    else:
        p = Path(cleaned)
        candidate = p.resolve() if p.is_absolute() else (ws_root / p).resolve()

    try:
        rel = candidate.relative_to(ws_root).as_posix()
    except ValueError:
        raise HTTPException(status_code=403, detail="Path must stay inside /workspace")
    return candidate, rel


def _build_file_download_url(rel_posix: str, download: bool = False) -> str:
    quoted = urllib.parse.quote(rel_posix.lstrip("/"), safe="/")
    params: List[str] = []
    if download:
        params.append("download=1")
    file_tok = MCP_TOKEN or API_KEY
    if file_tok:
        params.append("token=" + urllib.parse.quote(file_tok, safe=""))
    qs = ("?" + "&".join(params)) if params else ""
    base = (
        PUBLIC_BASE_URL or RUNTIME.get("detected_base_url") or RUNTIME.get("tunnel_url") or ""
    ).rstrip("/")
    return f"{base}/files/{quoted}{qs}"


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


def build_mcp_tools() -> List[Dict[str, Any]]:
    tools: List[Dict[str, Any]] = []
    if ENABLE_WORKSPACE_MCP:
        tools.extend(
            [
                {
                    "name": "run_command",
                    "description": (
                        "Execute a short (<60s) bash shell command inside the Linux container. "
                        f"Output is capped at {MCP_MAX_OUTPUT_CHARS:,} chars (head+tail kept). "
                        "For long commands (>45s), use start_job + check_job instead."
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
                                "description": "Timeout in seconds (default 60, max 90)",
                            },
                        },
                        "required": ["command"],
                    },
                },
                {
                    "name": "start_job",
                    "description": (
                        "Start a long-running background shell command without hitting HTTP timeouts. "
                        "Returns a job_id; poll with check_job until status != 'running'."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string", "description": "Bash command to run in background"},
                            "cwd": {
                                "type": "string",
                                "description": "Working directory (default /workspace)",
                            },
                            "timeout": {
                                "type": "integer",
                                "description": f"Max runtime in seconds (default {DEFAULT_JOB_TIMEOUT_SEC}, max {MAX_JOB_TIMEOUT_SEC})",
                            },
                        },
                        "required": ["command"],
                    },
                },
                {
                    "name": "check_job",
                    "description": (
                        "Check status (running/completed/failed/timed_out/stopped), exit code, and recent log tail "
                        "of a background job started with start_job."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "job_id": {"type": "string", "description": "Job ID returned by start_job"},
                            "tail_chars": {
                                "type": "integer",
                                "description": "Characters of log tail to return (default 5000)",
                            },
                        },
                        "required": ["job_id"],
                    },
                },
                {
                    "name": "stop_job",
                    "description": "Terminate a running background job and its child processes.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "job_id": {"type": "string", "description": "Job ID to terminate"},
                        },
                        "required": ["job_id"],
                    },
                },
                {
                    "name": "list_jobs",
                    "description": "List active and recently finished background jobs.",
                    "inputSchema": {"type": "object", "properties": {}},
                },
                {
                    "name": "get_download_url",
                    "description": (
                        "Generate a private, clickable /files download/preview URL for any file inside /workspace "
                        "so the user can view or save it on their phone."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "Path inside /workspace (e.g. 'out/result.mp4' or '/workspace/report.txt')",
                            },
                            "download": {
                                "type": "boolean",
                                "description": "If true, forces attachment download instead of inline preview (default false)",
                            },
                        },
                        "required": ["path"],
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


def build_openai_tools() -> List[Dict[str, Any]]:
    """Converts MCP_TOOLS into OpenAI / OpenRouter `tools` schema."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["inputSchema"],
            },
        }
        for t in MCP_TOOLS
    ]


OPENAI_TOOLS = build_openai_tools()


def execute_mcp_tool(name: str, args: Dict[str, Any]) -> Tuple[str, bool]:
    if name == "browse_url":
        url = str(args.get("url", "")).strip()
        if not url:
            return "[error] url is required", True
        raw_wait = args.get("wait_ms")
        wait_ms = 1500 if raw_wait is None else max(0, min(int(raw_wait), 10000))
        return run_cloakbrowser_fetch(url, wait_ms=wait_ms)

    if not ENABLE_WORKSPACE_MCP:
        return f"[error] Workspace tools are disabled (tool '{name}' unavailable).", True

    if name == "start_job":
        return start_async_job(
            str(args.get("command", "")),
            args.get("cwd"),
            args.get("timeout"),
        )

    if name == "check_job":
        return check_async_job(str(args.get("job_id", "")), args.get("tail_chars"))

    if name == "stop_job":
        return stop_async_job(str(args.get("job_id", "")))

    if name == "list_jobs":
        return list_async_jobs()

    if name == "get_download_url":
        try:
            raw_p = str(args.get("path", "")).strip()
            if not raw_p:
                return "[error] path is required", True
            target, rel = _resolve_workspace_safe(raw_p)
            if not target.exists():
                return f"[error] File not found inside /workspace: {target}", True
            if target.is_dir():
                return f"[error] Path is a directory, not a file: {target}", True
            size_bytes = target.stat().st_size
            force_dl = bool(args.get("download", False))
            preview_url = _build_file_download_url(rel, download=False)
            download_url = _build_file_download_url(rel, download=True)
            return (
                json.dumps(
                    {
                        "path": str(target),
                        "relative_path": rel,
                        "size_bytes": size_bytes,
                        "size_mb": round(size_bytes / (1024 * 1024), 2),
                        "url": download_url if force_dl else preview_url,
                        "preview_url": preview_url,
                        "download_url": download_url,
                    },
                    indent=2,
                ),
                False,
            )
        except HTTPException as e:
            return f"[error] {e.detail}", True
        except Exception as e:
            return f"[error] {e}", True

    if name == "run_command":
        cmd = str(args.get("command", ""))
        cwd = str(args.get("cwd") or WORKSPACE_DIR)
        raw_timeout = args.get("timeout")
        timeout = max(1, min(60 if raw_timeout is None else int(raw_timeout), 90))
        if not os.path.isdir(cwd):
            return f"[error] Working directory does not exist: {cwd}", True
        try:
            proc = subprocess.Popen(
                ["bash", "-c", cmd],
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                out_txt, err_txt = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                _kill_proc_group(proc)
                try:
                    proc.communicate(timeout=3)
                except Exception:
                    pass
                return (
                    f"[error] Command timed out after {timeout}s — use start_job + check_job for long commands",
                    True,
                )

            res = SimpleNamespace(returncode=proc.returncode, stdout=out_txt, stderr=err_txt)
            header = f"[exit_code={res.returncode}]\n"
            body = ((res.stdout or "") + (f"\n[stderr]\n{res.stderr}" if res.stderr else "")).strip()
            body_limit = max(200, MCP_MAX_OUTPUT_CHARS - len(header))
            body = _truncate_head_tail(
                body, body_limit, "narrow output with head, tail, grep, or sed"
            )
            return header + body, (res.returncode != 0)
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
# Persistent Chat Sessions, Token Estimation & Compress Chat
# ==============================================================================
SESSION_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")


def _session_path(session_id: str) -> Path:
    if not SESSION_ID_RE.match(session_id or ""):
        raise HTTPException(status_code=400, detail="Invalid session_id")
    return SESSIONS_DIR / f"{session_id}.json"


def estimate_messages_tokens(messages: List[Dict[str, Any]]) -> int:
    """Fast heuristic token estimate (~3.6 chars/token including tool JSON)."""
    total_chars = 0
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            total_chars += len(content)
        elif content is not None:
            total_chars += len(json.dumps(content, ensure_ascii=False))
        if m.get("reasoning"):
            total_chars += len(str(m["reasoning"]))
        if m.get("tool_calls"):
            total_chars += len(json.dumps(m["tool_calls"], ensure_ascii=False))
        total_chars += 16
    return max(0, int(total_chars / 3.6))


def _default_chat_model() -> str:
    if OPENROUTER_API_KEY:
        return OPENROUTER_DEFAULT_MODEL
    if RUNTIME["local_llm_ready"]:
        return f"local:{MODEL_ALIAS}"
    return OPENROUTER_DEFAULT_MODEL


def create_session(title: str = "New Chat", model: Optional[str] = None, system_prompt: Optional[str] = None) -> Dict[str, Any]:
    now = time.time()
    sid = uuid.uuid4().hex[:12]
    sess = {
        "id": sid,
        "title": (title or "New Chat").strip()[:80],
        "model": (model or _default_chat_model()).strip(),
        "system_prompt": DEFAULT_SYSTEM_PROMPT if system_prompt is None else system_prompt,
        "max_tool_rounds": MAX_TOOL_ROUNDS_PER_TURN,
        "tools_enabled": True,
        "auto_compress_tokens": AUTO_COMPRESS_TOKENS,
        "messages": [],
        "compressed_count": 0,
        "created_at": now,
        "updated_at": now,
    }
    save_session(sess)
    return sess


def load_session(session_id: str) -> Dict[str, Any]:
    p = _session_path(session_id)
    with SESSIONS_LOCK:
        if not p.exists():
            raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
        data = json.loads(p.read_text(encoding="utf-8"))
    data.setdefault("messages", [])
    data.setdefault("system_prompt", DEFAULT_SYSTEM_PROMPT)
    data.setdefault("max_tool_rounds", MAX_TOOL_ROUNDS_PER_TURN)
    data.setdefault("tools_enabled", True)
    data.setdefault("auto_compress_tokens", AUTO_COMPRESS_TOKENS)
    data.setdefault("compressed_count", 0)
    return data


def save_session(sess: Dict[str, Any]) -> None:
    p = _session_path(sess["id"])
    sess["updated_at"] = time.time()
    with SESSIONS_LOCK:
        SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(sess, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)


def delete_session(session_id: str) -> None:
    p = _session_path(session_id)
    with SESSIONS_LOCK:
        if p.exists():
            p.unlink()


def list_sessions_meta() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with SESSIONS_LOCK:
        if not SESSIONS_DIR.exists():
            return []
        for p in SESSIONS_DIR.glob("*.json"):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                msgs = data.get("messages") or []
                items.append(
                    {
                        "id": data["id"],
                        "title": data.get("title") or "Untitled",
                        "model": data.get("model") or _default_chat_model(),
                        "message_count": len(msgs),
                        "est_tokens": estimate_messages_tokens(msgs),
                        "compressed_count": data.get("compressed_count", 0),
                        "updated_at": data.get("updated_at", 0),
                    }
                )
            except Exception:
                continue
    items.sort(key=lambda x: x["updated_at"], reverse=True)
    return items[:100]


def _resolve_backend(model_id: str, override_openrouter_key: str = "") -> Tuple[str, str, Dict[str, str], str]:
    """Returns (endpoint_url, effective_model, headers, backend_name)."""
    m = (model_id or _default_chat_model()).strip()
    if m.startswith("local:") or m in (MODEL_ALIAS, THINK_ALIAS):
        if not RUNTIME["local_llm_ready"]:
            raise HTTPException(
                status_code=503,
                detail="Local llama-server is not running (SKIP_LOCAL_LLM=true or still loading). Pick an OpenRouter model.",
            )
        real_model = m[len("local:"):] if m.startswith("local:") else m
        return (
            f"http://127.0.0.1:{INTERNAL_LLAMA_PORT}/v1/chat/completions",
            real_model,
            {"Content-Type": "application/json"},
            "local",
        )

    or_key = (override_openrouter_key or OPENROUTER_API_KEY).strip()
    if not or_key:
        raise HTTPException(
            status_code=400,
            detail="OPENROUTER_API_KEY is not set. Add it in SaladCloud Environment Variables or in /chat Settings.",
        )
    referer = PUBLIC_BASE_URL or RUNTIME.get("detected_base_url") or RUNTIME.get("tunnel_url") or "https://salad.cloud"
    headers = {
        "Authorization": f"Bearer {or_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": referer,
        "X-OpenRouter-Title": OPENROUTER_SITE_TITLE,
    }
    return f"{OPENROUTER_BASE_URL}/chat/completions", m, headers, "openrouter"


def _build_api_messages(sess: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Builds clean OpenAI/OpenRouter messages array from stored session messages."""
    out: List[Dict[str, Any]] = []
    sys_prompt = (sess.get("system_prompt") or "").strip()
    if sys_prompt:
        out.append({"role": "system", "content": sys_prompt})

    for m in sess.get("messages") or []:
        role = m.get("role")
        if role == "user":
            out.append({"role": "user", "content": str(m.get("content") or "")})
        elif role == "assistant":
            msg: Dict[str, Any] = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("tool_calls"):
                msg["tool_calls"] = m["tool_calls"]
                if not msg["content"]:
                    msg["content"] = None
            out.append(msg)
        elif role == "tool":
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": str(m.get("tool_call_id") or ""),
                    "name": str(m.get("name") or ""),
                    "content": str(m.get("content") or ""),
                }
            )
    return out


def _safe_split_for_compression(messages: List[Dict[str, Any]], keep_recent_turns: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Splits messages on a clean `user` message boundary so tool_calls/tool pairs are never orphaned."""
    user_indices = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    if len(user_indices) <= keep_recent_turns:
        if len(messages) <= 4:
            return [], messages
        split_at = user_indices[-1] if user_indices else len(messages) - 2
        if split_at <= 0:
            return [], messages
        return messages[:split_at], messages[split_at:]

    split_at = user_indices[-keep_recent_turns]
    return messages[:split_at], messages[split_at:]


def _format_transcript_for_summary(messages: List[Dict[str, Any]], max_chars: int = 45000) -> str:
    parts: List[str] = []
    for m in messages:
        role = m.get("role", "unknown").upper()
        if role == "ASSISTANT" and m.get("tool_calls"):
            tc_names = ", ".join(
                (tc.get("function") or {}).get("name", "?") for tc in m["tool_calls"]
            )
            txt = (m.get("content") or "").strip()
            parts.append(f"ASSISTANT: {txt}\n[Called tools: {tc_names}]".strip())
        elif role == "TOOL":
            tname = m.get("name") or "tool"
            body = _truncate_head_tail(str(m.get("content") or ""), 1200, "trimmed for summary")
            parts.append(f"TOOL({tname}): {body}")
        else:
            body = _truncate_head_tail(str(m.get("content") or ""), 2500, "trimmed for summary")
            parts.append(f"{role}: {body}")
    joined = "\n\n".join(parts)
    return _truncate_head_tail(joined, max_chars, "middle of older history omitted")


async def compress_session_messages(
    sess: Dict[str, Any],
    keep_recent_turns: int = COMPRESS_KEEP_RECENT,
    override_openrouter_key: str = "",
) -> Dict[str, Any]:
    msgs = sess.get("messages") or []
    before_tokens = estimate_messages_tokens(msgs)
    older, recent = _safe_split_for_compression(msgs, max(1, keep_recent_turns))

    if not older:
        return {
            "compressed": False,
            "reason": "Conversation is already short — nothing older to compress.",
            "before_tokens": before_tokens,
            "after_tokens": before_tokens,
            "message_count": len(msgs),
        }

    transcript = _format_transcript_for_summary(older)
    summary_model = OPENROUTER_SUMMARY_MODEL or sess.get("model") or _default_chat_model()
    endpoint, eff_model, headers, backend = _resolve_backend(summary_model, override_openrouter_key)

    payload: Dict[str, Any] = {
        "model": eff_model,
        "stream": False,
        "temperature": 0.2,
        "max_tokens": 1200,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Compress the conversation history below into a dense, accurate working-memory brief "
                    "for continuing the task. Preserve exact file paths, commands that worked/failed, "
                    "key decisions, user preferences, active job IDs, and pending next steps. "
                    "Use concise bullet points under: Goal, Completed & Files, Decisions/Constraints, Next Steps."
                ),
            },
            {"role": "user", "content": transcript},
        ],
    }
    if backend == "local":
        payload, _ = _prepare_qwen4_payload(payload)

    timeout = httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(endpoint, headers=headers, json=payload)

    if resp.status_code != 200:
        err_txt = resp.text[:500]
        raise HTTPException(
            status_code=502, detail=f"Compression call failed (HTTP {resp.status_code}): {err_txt}"
        )

    data = resp.json()
    summary_text = (
        ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    ).strip()
    if not summary_text:
        raise HTTPException(status_code=502, detail="Compression returned an empty summary.")

    summary_msg = {
        "role": "user",
        "content": f"[Compressed Chat Summary — {len(older)} earlier messages compacted]\n\n{summary_text}",
        "is_summary": True,
        "ts": time.time(),
    }
    ack_msg = {
        "role": "assistant",
        "content": "Understood — continuing with the compressed context above.",
        "is_summary_ack": True,
        "ts": time.time(),
    }

    sess["messages"] = [summary_msg, ack_msg] + recent
    sess["compressed_count"] = int(sess.get("compressed_count", 0)) + 1
    save_session(sess)

    after_tokens = estimate_messages_tokens(sess["messages"])
    log(
        f"CHAT compress session={sess['id']} msgs {len(msgs)}->{len(sess['messages'])} "
        f"est_tokens {before_tokens:,}->{after_tokens:,}"
    )
    return {
        "compressed": True,
        "compacted_messages": len(older),
        "before_tokens": before_tokens,
        "after_tokens": after_tokens,
        "message_count": len(sess["messages"]),
        "summary": summary_text,
    }


async def _stream_llm_round(
    endpoint: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    emit_cb,
) -> Dict[str, Any]:
    """Streams one OpenRouter/local Chat Completions turn and returns assembled assistant message."""
    timeout = httpx.Timeout(connect=15.0, read=UPSTREAM_READ_TIMEOUT, write=30.0, pool=10.0)
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    tool_calls_map: Dict[int, Dict[str, Any]] = {}
    finish_reason: Optional[str] = None
    usage: Optional[Dict[str, Any]] = None

    async with httpx.AsyncClient(timeout=timeout) as client:
        async with client.stream("POST", endpoint, headers=headers, json=payload) as resp:
            if resp.status_code != 200:
                err_bytes = await resp.aread()
                err_txt = err_bytes.decode("utf-8", errors="replace")[:1500]
                try:
                    err_obj = json.loads(err_txt)
                    msg = (err_obj.get("error") or {}).get("message") or err_txt
                except Exception:
                    msg = err_txt
                raise RuntimeError(f"HTTP {resp.status_code}: {msg}")

            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    obj = json.loads(data_str)
                except Exception:
                    continue

                if obj.get("error"):
                    err_msg = (
                        obj["error"].get("message")
                        if isinstance(obj["error"], dict)
                        else str(obj["error"])
                    )
                    raise RuntimeError(f"Provider stream error: {err_msg}")

                if obj.get("usage"):
                    usage = obj["usage"]

                choices = obj.get("choices") or []
                if not choices:
                    continue
                ch = choices[0]
                fr = ch.get("finish_reason")
                if fr:
                    finish_reason = str(fr)
                delta = ch.get("delta") or {}

                r_chunk = delta.get("reasoning") or delta.get("reasoning_content")
                if r_chunk:
                    r_str = str(r_chunk)
                    reasoning_parts.append(r_str)
                    await emit_cb("reasoning", {"text": r_str})

                c_chunk = delta.get("content")
                if c_chunk:
                    c_str = str(c_chunk)
                    content_parts.append(c_str)
                    await emit_cb("token", {"text": c_str})

                tc_deltas = delta.get("tool_calls") or []
                for tc in tc_deltas:
                    idx = int(tc.get("index", 0))
                    entry = tool_calls_map.setdefault(
                        idx,
                        {
                            "id": "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if tc.get("id"):
                        entry["id"] = str(tc["id"])
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["function"]["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += str(fn["arguments"])

    tool_calls: List[Dict[str, Any]] = []
    for idx in sorted(tool_calls_map.keys()):
        tc = tool_calls_map[idx]
        if not tc["id"]:
            tc["id"] = f"call_{uuid.uuid4().hex[:12]}"
        if tc["function"]["name"]:
            tool_calls.append(tc)

    return {
        "role": "assistant",
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason or "stop",
        "usage": usage,
    }


def _sse_frame(event: str, data: Dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")


# ==============================================================================
# Conservative Stream Loop Breaker (For /v1/* local proxy)
# ==============================================================================
def detect_degenerate_loop(buffer: str) -> bool:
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
# Mobile-Friendly /chat Web UI (Embedded HTML/CSS/JS — Optimized for iPhone Safari)
# ==============================================================================
CHAT_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<title>Salad AI Chat</title>
<style>
:root{
  --bg:#0b0e14;--panel:#121722;--panel2:#192030;--border:#263044;
  --text:#e8edf5;--muted:#8d9ab3;--accent:#4f8cff;--accent2:#2563eb;
  --green:#22c55e;--amber:#f59e0b;--red:#ef4444;--user:#1d3557;
}
*{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
html,body{margin:0;padding:0;height:100%;background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;overscroll-behavior:none}
.app{display:flex;flex-direction:column;height:100dvh;max-width:960px;margin:0 auto;position:relative}
.topbar{
  display:flex;align-items:center;gap:8px;padding:10px 12px;
  padding-top:max(10px,env(safe-area-inset-top));
  background:var(--panel);border-bottom:1px solid var(--border);flex-shrink:0;z-index:10
}
.btn{
  background:var(--panel2);color:var(--text);border:1px solid var(--border);
  border-radius:10px;padding:7px 11px;font-size:13px;font-weight:600;cursor:pointer;
  display:inline-flex;align-items:center;gap:5px;white-space:nowrap
}
.btn:active{opacity:.75}
.btn-primary{background:var(--accent2);border-color:var(--accent);color:#fff}
.btn-amber{background:#3b2708;border-color:#925b0b;color:#fcd34d}
.btn-danger{background:#3b1116;border-color:#7f1d1d;color:#fca5a5}
.btn-sm{padding:5px 9px;font-size:12px;border-radius:8px}
.title-wrap{flex:1;min-width:0;display:flex;flex-direction:column}
.chat-title{font-size:14px;font-weight:700;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.meta-row{display:flex;align-items:center;gap:6px;font-size:11px;color:var(--muted);margin-top:2px;overflow:hidden}
.pill{background:var(--panel2);border:1px solid var(--border);border-radius:999px;padding:1px 7px;font-size:10.5px;color:var(--muted);white-space:nowrap}
.pill.ok{color:#86efac;border-color:#166534;background:#0d2818}
.pill.warn{color:#fcd34d;border-color:#925b0b;background:#2e1e06}
.messages{flex:1;overflow-y:auto;padding:14px 12px 18px;display:flex;flex-direction:column;gap:12px;-webkit-overflow-scrolling:touch}
.empty{margin:auto;text-align:center;max-width:340px;color:var(--muted);padding:20px}
.empty h2{color:var(--text);font-size:18px;margin:0 0 8px}
.empty p{font-size:13.5px;line-height:1.45;margin:0 0 14px}
.quick-chips{display:flex;flex-wrap:wrap;gap:8px;justify-content:center}
.msg{display:flex;flex-direction:column;max-width:100%}
.msg.user{align-items:flex-end}
.msg.assistant{align-items:flex-start}
.bubble{
  padding:11px 13px;border-radius:14px;font-size:15px;line-height:1.5;
  word-break:break-word;max-width:92%
}
.msg.user .bubble{background:var(--user);border:1px solid #2b4c7e;border-bottom-right-radius:4px}
.msg.assistant .bubble{background:var(--panel);border:1px solid var(--border);border-bottom-left-radius:4px;width:100%;max-width:100%}
.msg.summary .bubble{background:#181e2c;border:1px dashed #3b5278;font-size:13px;color:#c7d4ea;width:100%;max-width:100%}
.bubble pre{background:#090c10;border:1px solid var(--border);border-radius:9px;padding:10px;overflow-x:auto;font-size:12.5px;line-height:1.45;margin:8px 0}
.bubble code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:13px;background:#0d121c;padding:1px 5px;border-radius:5px}
.bubble pre code{background:none;padding:0}
.bubble a{color:#7cc0ff;text-decoration:underline}
.tool-card{
  margin:6px 0;background:#0e131e;border:1px solid var(--border);border-radius:10px;overflow:hidden;font-size:12.5px
}
.tool-card summary{
  padding:8px 10px;cursor:pointer;list-style:none;display:flex;align-items:center;gap:7px;font-weight:600;color:#cbd5e1
}
.tool-card summary::-webkit-details-marker{display:none}
.tool-badge{font-size:10.5px;padding:1px 6px;border-radius:6px;background:#1e293b;color:#93c5fd;font-family:ui-monospace,monospace}
.tool-badge.err{background:#3b1116;color:#fca5a5}
.tool-badge.run{background:#2e1e06;color:#fcd34d}
.tool-body{border-top:1px solid var(--border);padding:8px 10px;font-family:ui-monospace,monospace;font-size:11.5px;white-space:pre-wrap;max-height:260px;overflow:auto;color:#b8c4d9}
.think-card{margin:0 0 8px;background:#0e1420;border:1px solid #24304a;border-radius:10px;font-size:12.5px}
.think-card summary{padding:7px 10px;cursor:pointer;color:#93c5fd;font-weight:600}
.think-body{padding:8px 10px;border-top:1px solid #24304a;color:#9fb1cc;white-space:pre-wrap;font-size:12px;max-height:220px;overflow:auto}
.banner{
  margin:4px 0;padding:10px 12px;border-radius:12px;background:#261b08;border:1px solid #925b0b;
  color:#fde68a;font-size:13px;display:flex;flex-wrap:wrap;align-items:center;gap:8px;justify-content:space-between
}
.status-line{font-size:12px;color:var(--muted);padding:0 14px 6px;min-height:18px;display:flex;align-items:center;gap:8px}
.composer{
  padding:8px 10px;padding-bottom:max(10px,env(safe-area-inset-bottom));
  background:var(--panel);border-top:1px solid var(--border);display:flex;flex-direction:column;gap:7px;flex-shrink:0
}
.composer-tools{display:flex;align-items:center;gap:6px;overflow-x:auto;padding-bottom:2px}
.composer-row{display:flex;align-items:flex-end;gap:8px}
textarea#prompt{
  flex:1;background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:12px;
  padding:10px 12px;font-size:16px;line-height:1.35;resize:none;max-height:140px;min-height:42px;
  font-family:inherit;outline:none
}
textarea#prompt:focus{border-color:var(--accent)}
.send-btn{height:42px;padding:0 16px;border-radius:12px;font-size:14px;font-weight:700}
.overlay{position:fixed;inset:0;background:rgba(0,0,0,.62);z-index:40;display:none}
.overlay.open{display:block}
.drawer{
  position:fixed;top:0;bottom:0;width:min(340px,88vw);background:var(--panel);z-index:50;
  display:flex;flex-direction:column;transition:transform .2s ease;
  padding-top:max(12px,env(safe-area-inset-top));padding-bottom:max(12px,env(safe-area-inset-bottom))
}
.drawer.left{left:0;border-right:1px solid var(--border);transform:translateX(-100%)}
.drawer.right{right:0;border-left:1px solid var(--border);transform:translateX(100%)}
.drawer.open{transform:translateX(0)}
.drawer-head{display:flex;align-items:center;justify-content:space-between;padding:8px 14px 12px;border-bottom:1px solid var(--border)}
.drawer-head h3{margin:0;font-size:15px}
.drawer-body{flex:1;overflow-y:auto;padding:12px 14px;display:flex;flex-direction:column;gap:12px}
.sess-item{
  padding:10px 11px;border-radius:10px;border:1px solid var(--border);background:var(--bg);
  cursor:pointer;display:flex;align-items:center;justify-content:space-between;gap:8px
}
.sess-item.active{border-color:var(--accent);background:#121e33}
.sess-meta{min-width:0;flex:1}
.sess-name{font-size:13.5px;font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.sess-sub{font-size:11px;color:var(--muted);margin-top:2px}
.field{display:flex;flex-direction:column;gap:5px}
.field label{font-size:12px;font-weight:600;color:var(--muted)}
.field input,.field select,.field textarea{
  background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:9px;
  padding:9px 10px;font-size:16px;font-family:inherit;outline:none
}
.field input:focus,.field select:focus,.field textarea:focus{border-color:var(--accent)}
.check-row{display:flex;align-items:center;justify-content:space-between;padding:6px 0;font-size:13.5px}
.modal{
  position:fixed;inset:0;background:rgba(5,8,14,.88);z-index:80;display:none;
  align-items:center;justify-content:center;padding:18px
}
.modal.open{display:flex}
.modal-card{
  width:min(380px,100%);background:var(--panel);border:1px solid var(--border);
  border-radius:16px;padding:18px;display:flex;flex-direction:column;gap:12px
}
.modal-card h2{margin:0;font-size:17px}
.modal-card p{margin:0;font-size:13px;color:var(--muted);line-height:1.4}
</style>
</head>
<body>
<div class="app">
  <header class="topbar">
    <button class="btn btn-sm" id="btnSessions" title="Chats">☰</button>
    <div class="title-wrap">
      <div class="chat-title" id="chatTitle">Salad AI Chat</div>
      <div class="meta-row">
        <span class="pill" id="pillModel">loading…</span>
        <span class="pill" id="pillTokens">0 tok</span>
      </div>
    </div>
    <button class="btn btn-sm btn-amber" id="btnCompress" title="Compress older messages">Compress</button>
    <button class="btn btn-sm" id="btnFiles" title="Browse /workspace files">Files</button>
    <button class="btn btn-sm" id="btnSettings" title="Settings">⚙</button>
  </header>

  <main class="messages" id="messages"></main>
  <div class="status-line" id="statusLine"></div>

  <footer class="composer">
    <div class="composer-tools">
      <span class="pill" id="pillRounds">Cap: 8 rounds</span>
      <span class="pill" id="pillTools">Tools: ON</span>
      <button class="btn btn-sm" id="btnContinue" style="display:none">▶ Continue</button>
      <button class="btn btn-sm" id="btnNewQuick">+ New</button>
    </div>
    <div class="composer-row">
      <textarea id="prompt" rows="1" placeholder="Message OpenRouter + container tools…"></textarea>
      <button class="btn btn-primary send-btn" id="btnSend">Send</button>
      <button class="btn btn-danger send-btn" id="btnStop" style="display:none">Stop</button>
    </div>
  </footer>
</div>

<div class="overlay" id="overlay"></div>

<aside class="drawer left" id="drawerSessions">
  <div class="drawer-head">
    <h3>Chats</h3>
    <div style="display:flex;gap:6px">
      <button class="btn btn-sm btn-primary" id="btnNewChat">+ New</button>
      <button class="btn btn-sm" id="closeSessions">✕</button>
    </div>
  </div>
  <div class="drawer-body" id="sessionList"></div>
</aside>

<aside class="drawer right" id="drawerSettings">
  <div class="drawer-head">
    <h3>Settings</h3>
    <button class="btn btn-sm" id="closeSettings">✕</button>
  </div>
  <div class="drawer-body">
    <div class="field">
      <label>Model ID (any OpenRouter slug, or local:qwen4-35b-a3b)</label>
      <input id="inpModel" list="modelList" placeholder="qwen/qwen3-coder">
      <datalist id="modelList"></datalist>
      <button class="btn btn-sm" id="btnRefreshModels">↻ Refresh OpenRouter Models</button>
    </div>
    <div class="field">
      <label>Max Tool Rounds Per Turn (prevents runaway loops)</label>
      <input id="inpMaxRounds" type="number" min="1" max="30" value="8">
    </div>
    <div class="check-row">
      <span>Enable Container Tools</span>
      <input id="chkTools" type="checkbox" checked style="width:20px;height:20px">
    </div>
    <div class="field">
      <label>Auto-Compress Threshold (est. tokens, 0 = off)</label>
      <input id="inpAutoCompress" type="number" min="0" step="5000" value="60000">
    </div>
    <div class="field">
      <label>System Prompt</label>
      <textarea id="inpSystem" rows="5"></textarea>
    </div>
    <div class="field">
      <label>Override OpenRouter API Key (optional; server key used if blank)</label>
      <input id="inpOrKey" type="password" placeholder="sk-or-v1-… (optional)">
    </div>
    <button class="btn btn-primary" id="btnSaveSettings">Save Settings</button>
    <div class="field" style="border-top:1px solid var(--border);padding-top:10px">
      <label>Server Status</label>
      <div id="serverStatusBox" style="font-size:12px;color:var(--muted);line-height:1.5"></div>
    </div>
    <button class="btn btn-danger btn-sm" id="btnLogout">Switch Access Token</button>
  </div>
</aside>

<div class="modal" id="authModal">
  <div class="modal-card">
    <h2>Unlock Salad AI Chat</h2>
    <p>Enter your <code>MCP_TOKEN</code> (or <code>API_KEY</code>) to connect to your container.</p>
    <input id="inpToken" type="password" placeholder="Paste MCP_TOKEN…" style="background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:10px;padding:10px;font-size:16px">
    <div id="authErr" style="color:#fca5a5;font-size:12.5px"></div>
    <button class="btn btn-primary" id="btnLogin">Connect</button>
  </div>
</div>

<script>
(() => {
  const qs = new URLSearchParams(location.search);
  const urlToken = qs.get("token");
  if (urlToken) {
    localStorage.setItem("salad_chat_token", urlToken.trim());
    qs.delete("token");
    const clean = location.pathname + (qs.toString() ? "?" + qs.toString() : "");
    history.replaceState({}, "", clean);
  }

  let TOKEN = localStorage.getItem("salad_chat_token") || "";
  let OR_KEY_OVERRIDE = localStorage.getItem("salad_or_key") || "";
  let CURRENT_SESSION = null;
  let ABORT_CTRL = null;
  let BUSY = false;

  const $ = (id) => document.getElementById(id);
  const messagesEl = $("messages");
  const statusEl = $("statusLine");
  const promptEl = $("prompt");

  function authHeaders(extra = {}) {
    const h = { ...extra };
    if (TOKEN) h["Authorization"] = "Bearer " + TOKEN;
    if (OR_KEY_OVERRIDE) h["X-OpenRouter-Key"] = OR_KEY_OVERRIDE;
    return h;
  }

  async function api(path, opts = {}) {
    const res = await fetch(path, {
      ...opts,
      headers: authHeaders({ "Content-Type": "application/json", ...(opts.headers || {}) })
    });
    if (res.status === 401) {
      showAuth("Invalid or missing token.");
      throw new Error("Unauthorized");
    }
    if (!res.ok) {
      let detail = "HTTP " + res.status;
      try { const j = await res.json(); detail = j.detail || j.error || detail; } catch {}
      throw new Error(detail);
    }
    return res.json();
  }

  function showAuth(msg = "") {
    $("authErr").textContent = msg;
    $("authModal").classList.add("open");
  }
  function hideAuth() {
    $("authModal").classList.remove("open");
  }

  function openDrawer(el) {
    $("overlay").classList.add("open");
    el.classList.add("open");
  }
  function closeDrawers() {
    $("overlay").classList.remove("open");
    $("drawerSessions").classList.remove("open");
    $("drawerSettings").classList.remove("open");
  }

  function escHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderMarkdown(raw) {
    const codeBlocks = [];
    let text = String(raw || "").replace(/```([\w-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push(`<pre><code>${escHtml(code)}</code></pre>`);
      return `@@CODEBLOCK_${idx}@@`;
    });
    text = escHtml(text);
    text = text.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    text = text.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    text = text.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+|\/files\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
    text = text.replace(/(^|[\s(])(https?:\/\/[^\s<)]+)/g, '$1<a href="$2" target="_blank" rel="noopener">$2</a>');
    text = text.replace(/\n/g, "<br>");
    for (let i = 0; i < codeBlocks.length; i++) {
      text = text.replace(`@@CODEBLOCK_${i}@@`, codeBlocks[i]);
    }
    return text;
  }

  function setBusy(v, status = "") {
    BUSY = v;
    $("btnSend").style.display = v ? "none" : "inline-flex";
    $("btnStop").style.display = v ? "inline-flex" : "none";
    $("btnCompress").disabled = v;
    statusEl.textContent = status;
  }

  function updateHeader() {
    if (!CURRENT_SESSION) return;
    $("chatTitle").textContent = CURRENT_SESSION.title || "New Chat";
    const m = CURRENT_SESSION.model || "";
    $("pillModel").textContent = m.length > 26 ? m.slice(0, 24) + "…" : m;
    const est = CURRENT_SESSION.est_tokens || 0;
    const pillTok = $("pillTokens");
    pillTok.textContent = est >= 1000 ? (est / 1000).toFixed(1) + "k tok" : est + " tok";
    const cap = CURRENT_SESSION.auto_compress_tokens || 60000;
    pillTok.className = "pill" + (cap > 0 && est >= cap * 0.8 ? " warn" : "");
    $("pillRounds").textContent = "Cap: " + (CURRENT_SESSION.max_tool_rounds || 8) + " rounds";
    $("pillTools").textContent = "Tools: " + (CURRENT_SESSION.tools_enabled !== false ? "ON" : "OFF");
  }

  function renderToolCard(name, argsText, resultText, isErr, isRunning) {
    const det = document.createElement("details");
    det.className = "tool-card";
    const badgeClass = isRunning ? "run" : (isErr ? "err" : "");
    const badgeText = isRunning ? "running…" : (isErr ? "error" : "ok");
    const preview = (argsText || "").replace(/\s+/g, " ").slice(0, 56);
    det.innerHTML =
      `<summary><span class="tool-badge ${badgeClass}">${escHtml(badgeText)}</span>` +
      `<span>${escHtml(name)}</span>` +
      `<span style="color:var(--muted);font-weight:400;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${escHtml(preview)}</span></summary>` +
      `<div class="tool-body"></div>`;
    const body = det.querySelector(".tool-body");
    body.textContent = (argsText ? "ARGS:\n" + argsText + "\n\n" : "") + (resultText ? "RESULT:\n" + resultText : "(running…)");
    return det;
  }

  function renderMessages() {
    messagesEl.innerHTML = "";
    const msgs = (CURRENT_SESSION && CURRENT_SESSION.messages) || [];
    if (!msgs.length) {
      const emp = document.createElement("div");
      emp.className = "empty";
      emp.innerHTML =
        `<h2>Salad AI Chat</h2>` +
        `<p>OpenRouter models directly wired to your container's bash, files, background jobs, and web tools — with automatic tool-round caps and 1-tap Compress Chat.</p>` +
        `<div class="quick-chips">` +
        `<button class="btn btn-sm" data-q="List the files in /workspace and check container CPU/RAM/GPU status.">Check Workspace</button>` +
        `<button class="btn btn-sm" data-q="List any running background jobs.">Check Jobs</button>` +
        `</div>`;
      emp.querySelectorAll("[data-q]").forEach((b) => {
        b.onclick = () => { promptEl.value = b.dataset.q; sendMessage(); };
      });
      messagesEl.appendChild(emp);
      return;
    }

    const toolResultById = {};
    for (const m of msgs) {
      if (m.role === "tool" && m.tool_call_id) toolResultById[m.tool_call_id] = m;
    }

    for (const m of msgs) {
      if (m.role === "tool") continue;
      const wrap = document.createElement("div");
      wrap.className = "msg " + (m.is_summary ? "summary" : m.role);
      const bub = document.createElement("div");
      bub.className = "bubble";

      if (m.reasoning) {
        const th = document.createElement("details");
        th.className = "think-card";
        th.innerHTML = `<summary>Thinking</summary><div class="think-body"></div>`;
        th.querySelector(".think-body").textContent = m.reasoning;
        bub.appendChild(th);
      }

      if (m.content) {
        const txt = document.createElement("div");
        txt.innerHTML = renderMarkdown(m.content);
        bub.appendChild(txt);
      }

      if (m.tool_calls && m.tool_calls.length) {
        for (const tc of m.tool_calls) {
          const fn = tc.function || {};
          const res = toolResultById[tc.id];
          bub.appendChild(
            renderToolCard(
              fn.name || "tool",
              fn.arguments || "",
              res ? res.content : "(no result)",
              res ? !!res.is_error : false,
              false
            )
          );
        }
      }

      wrap.appendChild(bub);
      messagesEl.appendChild(wrap);
    }
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  async function loadConfigAndModels() {
    try {
      const cfg = await api("/api/chat/config");
      const box = $("serverStatusBox");
      box.innerHTML =
        `Version: <strong>${escHtml(cfg.version)}</strong><br>` +
        `OpenRouter key: <strong>${cfg.openrouter_key_set ? "configured" : "not set"}</strong><br>` +
        `Local LLM: <strong>${cfg.local_llm_ready ? cfg.local_model : (cfg.skip_local_llm ? "skipped (OpenRouter-only)" : cfg.phase)}</strong><br>` +
        `CloakBrowser: <strong>${cfg.browser_ready ? "ready" : "off/loading"}</strong><br>` +
        `Tunnel: <strong>${escHtml(cfg.tunnel_url || cfg.tunnel_phase)}</strong>`;
    } catch {}
    refreshModels(false);
  }

  async function refreshModels(force = false) {
    try {
      const data = await api("/api/chat/models" + (force ? "?refresh=1" : ""));
      const dl = $("modelList");
      dl.innerHTML = "";
      for (const m of (data.models || [])) {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.label = m.name || m.id;
        dl.appendChild(opt);
      }
    } catch {}
  }

  async function refreshSessionList() {
    const data = await api("/api/chat/sessions");
    const list = $("sessionList");
    list.innerHTML = "";
    for (const s of (data.sessions || [])) {
      const item = document.createElement("div");
      item.className = "sess-item" + (CURRENT_SESSION && CURRENT_SESSION.id === s.id ? " active" : "");
      item.innerHTML =
        `<div class="sess-meta"><div class="sess-name">${escHtml(s.title)}</div>` +
        `<div class="sess-sub">${s.message_count} msgs · ${(s.est_tokens/1000).toFixed(1)}k tok</div></div>` +
        `<button class="btn btn-sm btn-danger" title="Delete">✕</button>`;
      item.querySelector(".sess-meta").onclick = async () => {
        await openSession(s.id);
        closeDrawers();
      };
      item.querySelector("button").onclick = async (e) => {
        e.stopPropagation();
        await api("/api/chat/sessions/" + s.id, { method: "DELETE" });
        if (CURRENT_SESSION && CURRENT_SESSION.id === s.id) {
          CURRENT_SESSION = null;
          await ensureSession();
        }
        await refreshSessionList();
      };
      list.appendChild(item);
    }
    return data.sessions || [];
  }

  async function openSession(id) {
    CURRENT_SESSION = await api("/api/chat/sessions/" + id);
    localStorage.setItem("salad_last_session", CURRENT_SESSION.id);
    syncSettingsInputs();
    updateHeader();
    renderMessages();
    $("btnContinue").style.display = "none";
  }

  async function createNewChat() {
    const model = CURRENT_SESSION ? CURRENT_SESSION.model : undefined;
    const sess = await api("/api/chat/sessions", {
      method: "POST",
      body: JSON.stringify({ model })
    });
    CURRENT_SESSION = sess;
    localStorage.setItem("salad_last_session", sess.id);
    syncSettingsInputs();
    updateHeader();
    renderMessages();
    $("btnContinue").style.display = "none";
    await refreshSessionList();
  }

  async function ensureSession() {
    const sessions = await refreshSessionList();
    const lastId = localStorage.getItem("salad_last_session");
    if (lastId && sessions.some((s) => s.id === lastId)) {
      await openSession(lastId);
    } else if (sessions.length) {
      await openSession(sessions[0].id);
    } else {
      await createNewChat();
    }
  }

  function syncSettingsInputs() {
    if (!CURRENT_SESSION) return;
    $("inpModel").value = CURRENT_SESSION.model || "";
    $("inpMaxRounds").value = CURRENT_SESSION.max_tool_rounds || 8;
    $("chkTools").checked = CURRENT_SESSION.tools_enabled !== false;
    $("inpAutoCompress").value = CURRENT_SESSION.auto_compress_tokens ?? 60000;
    $("inpSystem").value = CURRENT_SESSION.system_prompt || "";
    $("inpOrKey").value = OR_KEY_OVERRIDE;
  }

  async function compressNow() {
    if (!CURRENT_SESSION || BUSY) return;
    setBusy(true, "Compressing older messages…");
    try {
      const res = await api("/api/chat/compress", {
        method: "POST",
        body: JSON.stringify({ session_id: CURRENT_SESSION.id })
      });
      await openSession(CURRENT_SESSION.id);
      await refreshSessionList();
      statusEl.textContent = res.compressed
        ? `Compressed ${res.compacted_messages} msgs (${(res.before_tokens/1000).toFixed(1)}k → ${(res.after_tokens/1000).toFixed(1)}k tok)`
        : (res.reason || "Already compact.");
    } catch (e) {
      statusEl.textContent = "Compress failed: " + e.message;
    } finally {
      setBusy(false, statusEl.textContent);
    }
  }

  async function sendMessage(overrideText = null) {
    if (BUSY || !CURRENT_SESSION) return;
    const text = (overrideText !== null ? overrideText : promptEl.value).trim();
    if (!text) return;

    if (overrideText === null) {
      promptEl.value = "";
      promptEl.style.height = "auto";
    }
    $("btnContinue").style.display = "none";

    const emptyEl = messagesEl.querySelector(".empty");
    if (emptyEl) emptyEl.remove();

    const userWrap = document.createElement("div");
    userWrap.className = "msg user";
    userWrap.innerHTML = `<div class="bubble">${renderMarkdown(text)}</div>`;
    messagesEl.appendChild(userWrap);

    const asstWrap = document.createElement("div");
    asstWrap.className = "msg assistant";
    const asstBub = document.createElement("div");
    asstBub.className = "bubble";
    asstWrap.appendChild(asstBub);
    messagesEl.appendChild(asstWrap);
    messagesEl.scrollTop = messagesEl.scrollHeight;

    let thinkDetails = null;
    let thinkBody = null;
    let textDiv = null;
    let rawText = "";
    const activeCards = {};

    ABORT_CTRL = new AbortController();
    setBusy(true, "Connecting…");

    try {
      const resp = await fetch("/api/chat/send", {
        method: "POST",
        headers: authHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({
          session_id: CURRENT_SESSION.id,
          message: text,
          model: CURRENT_SESSION.model,
          max_tool_rounds: CURRENT_SESSION.max_tool_rounds,
          tools_enabled: CURRENT_SESSION.tools_enabled
        }),
        signal: ABORT_CTRL.signal
      });

      if (resp.status === 401) {
        showAuth("Session unauthorized.");
        throw new Error("Unauthorized");
      }
      if (!resp.ok) {
        let detail = "HTTP " + resp.status;
        try { const j = await resp.json(); detail = j.detail || detail; } catch {}
        throw new Error(detail);
      }

      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      let hitCap = false;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let sep;
        while ((sep = buf.indexOf("\n\n")) !== -1) {
          const block = buf.slice(0, sep);
          buf = buf.slice(sep + 2);
          let ev = "message";
          const dataLines = [];
          for (const line of block.split("\n")) {
            if (line.startsWith("event:")) ev = line.slice(6).trim();
            else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
          }
          if (!dataLines.length) continue;
          let payload = {};
          try { payload = JSON.parse(dataLines.join("\n")); } catch { continue; }

          if (ev === "status") {
            statusEl.textContent = payload.text || "";
          } else if (ev === "auto_compressed") {
            const b = document.createElement("div");
            b.className = "banner";
            b.textContent = `Auto-compressed older chat (${(payload.before_tokens/1000).toFixed(1)}k → ${(payload.after_tokens/1000).toFixed(1)}k tok)`;
            messagesEl.insertBefore(b, userWrap);
          } else if (ev === "reasoning") {
            if (!thinkDetails) {
              thinkDetails = document.createElement("details");
              thinkDetails.className = "think-card";
              thinkDetails.innerHTML = `<summary>Thinking…</summary><div class="think-body"></div>`;
              thinkBody = thinkDetails.querySelector(".think-body");
              asstBub.appendChild(thinkDetails);
            }
            thinkBody.textContent += payload.text || "";
          } else if (ev === "token") {
            if (!textDiv) {
              textDiv = document.createElement("div");
              asstBub.appendChild(textDiv);
            }
            rawText += payload.text || "";
            textDiv.innerHTML = renderMarkdown(rawText);
            messagesEl.scrollTop = messagesEl.scrollHeight;
          } else if (ev === "tool_start") {
            textDiv = null;
            rawText = "";
            const card = renderToolCard(payload.name, payload.arguments || "", "", false, true);
            activeCards[payload.id] = card;
            asstBub.appendChild(card);
            statusEl.textContent = `Round ${payload.round}/${payload.max_rounds}: running ${payload.name}…`;
            messagesEl.scrollTop = messagesEl.scrollHeight;
          } else if (ev === "tool_result") {
            const card = activeCards[payload.id];
            if (card) {
              const badge = card.querySelector(".tool-badge");
              badge.className = "tool-badge" + (payload.is_error ? " err" : "");
              badge.textContent = payload.is_error ? "error" : `ok (${payload.elapsed_ms}ms)`;
              card.querySelector(".tool-body").textContent =
                `ARGS:\n${payload.arguments || ""}\n\nRESULT:\n${payload.output || ""}`;
            }
            messagesEl.scrollTop = messagesEl.scrollHeight;
          } else if (ev === "round_cap") {
            hitCap = true;
            const ban = document.createElement("div");
            ban.className = "banner";
            ban.innerHTML =
              `<span>Paused at tool-round cap (${payload.rounds}/${payload.max_rounds}) to prevent hangs.</span>` +
              `<div style="display:flex;gap:6px"><button class="btn btn-sm btn-amber" data-act="compress">Compress</button>` +
              `<button class="btn btn-sm btn-primary" data-act="cont">Continue</button></div>`;
            ban.querySelector('[data-act="compress"]').onclick = () => compressNow();
            ban.querySelector('[data-act="cont"]').onclick = () => sendMessage("continue");
            asstBub.appendChild(ban);
            $("btnContinue").style.display = "inline-flex";
          } else if (ev === "error") {
            const errDiv = document.createElement("div");
            errDiv.style.color = "#fca5a5";
            errDiv.style.marginTop = "6px";
            errDiv.textContent = "Error: " + (payload.message || "unknown error");
            asstBub.appendChild(errDiv);
          } else if (ev === "done") {
            if (thinkDetails) thinkDetails.querySelector("summary").textContent = "Thinking";
            if (payload.est_tokens !== undefined) {
              CURRENT_SESSION.est_tokens = payload.est_tokens;
              if (payload.title) CURRENT_SESSION.title = payload.title;
              updateHeader();
            }
            statusEl.textContent = hitCap
              ? "Paused at tool-round cap — tap Compress or Continue."
              : `Done (${payload.rounds || 0} tool rounds · ${((payload.est_tokens || 0)/1000).toFixed(1)}k est tok)`;
          }
        }
      }
      await openSession(CURRENT_SESSION.id);
      if (hitCap) $("btnContinue").style.display = "inline-flex";
      await refreshSessionList();
    } catch (e) {
      if (e.name === "AbortError") {
        statusEl.textContent = "Stopped.";
      } else {
        statusEl.textContent = "Error: " + e.message;
        const errDiv = document.createElement("div");
        errDiv.style.color = "#fca5a5";
        errDiv.textContent = "Error: " + e.message;
        asstBub.appendChild(errDiv);
      }
    } finally {
      ABORT_CTRL = null;
      setBusy(false, statusEl.textContent);
    }
  }

  $("btnSessions").onclick = () => openDrawer($("drawerSessions"));
  $("closeSessions").onclick = closeDrawers;
  $("btnSettings").onclick = () => { syncSettingsInputs(); openDrawer($("drawerSettings")); };
  $("closeSettings").onclick = closeDrawers;
  $("overlay").onclick = closeDrawers;
  $("btnNewChat").onclick = async () => { await createNewChat(); closeDrawers(); };
  $("btnNewQuick").onclick = () => createNewChat();
  $("btnCompress").onclick = compressNow;
  $("btnContinue").onclick = () => sendMessage("continue");
  $("btnFiles").onclick = () => {
    const u = "/files?html=1" + (TOKEN ? "&token=" + encodeURIComponent(TOKEN) : "");
    window.open(u, "_blank");
  };
  $("btnRefreshModels").onclick = () => refreshModels(true);
  $("btnSaveSettings").onclick = async () => {
    if (!CURRENT_SESSION) return;
    OR_KEY_OVERRIDE = $("inpOrKey").value.trim();
    if (OR_KEY_OVERRIDE) localStorage.setItem("salad_or_key", OR_KEY_OVERRIDE);
    else localStorage.removeItem("salad_or_key");
    const patch = {
      model: $("inpModel").value.trim() || CURRENT_SESSION.model,
      max_tool_rounds: Math.max(1, Math.min(30, parseInt($("inpMaxRounds").value || "8", 10))),
      tools_enabled: $("chkTools").checked,
      auto_compress_tokens: Math.max(0, parseInt($("inpAutoCompress").value || "0", 10)),
      system_prompt: $("inpSystem").value
    };
    CURRENT_SESSION = await api("/api/chat/sessions/" + CURRENT_SESSION.id, {
      method: "PATCH",
      body: JSON.stringify(patch)
    });
    updateHeader();
    closeDrawers();
    statusEl.textContent = "Settings saved.";
  };
  $("btnLogout").onclick = () => {
    localStorage.removeItem("salad_chat_token");
    TOKEN = "";
    closeDrawers();
    showAuth("");
  };
  $("btnLogin").onclick = async () => {
    TOKEN = $("inpToken").value.trim();
    localStorage.setItem("salad_chat_token", TOKEN);
    try {
      await api("/api/chat/config");
      hideAuth();
      await init();
    } catch {
      showAuth("Token rejected by server.");
    }
  };
  $("btnSend").onclick = () => sendMessage();
  $("btnStop").onclick = () => { if (ABORT_CTRL) ABORT_CTRL.abort(); };
  promptEl.addEventListener("input", () => {
    promptEl.style.height = "auto";
    promptEl.style.height = Math.min(promptEl.scrollHeight, 140) + "px";
  });
  promptEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && window.innerWidth > 720) {
      e.preventDefault();
      sendMessage();
    }
  });

  async function init() {
    try {
      await loadConfigAndModels();
      await ensureSession();
    } catch (e) {
      if (e.message !== "Unauthorized") statusEl.textContent = "Init error: " + e.message;
    }
  }
  init();
})();
</script>
</body>
</html>
"""


# ==============================================================================
# FastAPI App (/chat, /api/chat/*, /health, /files/*, /v1/*, /mcp)
# ==============================================================================
@asynccontextmanager
async def lifespan(_app: FastAPI):
    log(
        f"Config v3.0-ai: skip_local_llm={SKIP_LOCAL_LLM} | openrouter_key_set={bool(OPENROUTER_API_KEY)} | "
        f"openrouter_default={OPENROUTER_DEFAULT_MODEL} | max_tool_rounds={MAX_TOOL_ROUNDS_PER_TURN} | "
        f"auto_compress={AUTO_COMPRESS_TOKENS} | mcp_max_chars={MCP_MAX_OUTPUT_CHARS} | "
        f"cloakbrowser={USE_CLOAKBROWSER} | cloudflared={ENABLE_CLOUDFLARED} "
        f"(mode={RUNTIME['tunnel_mode']}, proto={CLOUDFLARED_PROTOCOL})"
    )
    threading.Thread(target=bootstrap_worker, daemon=True).start()
    if ENABLE_CLOUDFLARED:
        threading.Thread(target=run_cloudflared_supervisor, daemon=True).start()
    yield
    stop_cloudflared()
    stop_all_jobs()
    stop_llama_server()


app = FastAPI(
    title="SaladCloud AI Chat (OpenRouter & Local LLM) + Workspace Tools Gateway",
    lifespan=lifespan,
)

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


def verify_file_auth(authorization: Optional[str], query_token: Optional[str]) -> None:
    expected = MCP_TOKEN or API_KEY
    if not expected:
        return
    if query_token and hmac.compare_digest(query_token.strip(), expected):
        return
    _check_bearer(
        authorization, expected, "Invalid token (pass ?token=MCP_TOKEN or Authorization: Bearer)"
    )


def _remember_request_origin(request: Request) -> None:
    if PUBLIC_BASE_URL:
        return
    host = (request.headers.get("x-forwarded-host") or request.headers.get("host") or "").strip()
    if not host or host.startswith("127.0.0.1") or host.startswith("localhost"):
        return
    proto = (
        (request.headers.get("x-forwarded-proto") or request.url.scheme or "https")
        .split(",")[0]
        .strip()
    )
    RUNTIME["detected_base_url"] = f"{proto}://{host}"


@app.get("/")
async def root() -> JSONResponse:
    return JSONResponse(
        {
            "service": "salad-ai-chat",
            "version": "3.0.0",
            "ready": RUNTIME["ready"],
            "phase": RUNTIME["phase"],
            "skip_local_llm": SKIP_LOCAL_LLM,
            "local_llm_ready": RUNTIME["local_llm_ready"],
            "openrouter_key_set": bool(OPENROUTER_API_KEY),
            "openrouter_default_model": OPENROUTER_DEFAULT_MODEL,
            "max_tool_rounds_per_turn": MAX_TOOL_ROUNDS_PER_TURN,
            "auto_compress_tokens": AUTO_COMPRESS_TOKENS,
            "gpu_profile": RUNTIME["gpu_profile"],
            "gpu_name": RUNTIME["gpu_name"],
            "vram_total_mib": RUNTIME["vram_total_mib"],
            "ram_total_gib": RUNTIME["ram_total_gib"],
            "disk_free_gb": RUNTIME["disk_free_gb"],
            "browser_ready": RUNTIME["browser_ready"],
            "tunnel_mode": RUNTIME["tunnel_mode"],
            "tunnel_ready": RUNTIME["tunnel_ready"],
            "tunnel_phase": RUNTIME["tunnel_phase"],
            "tunnel_url": RUNTIME["tunnel_url"],
            "tunnel_error": RUNTIME["tunnel_error"],
            "chat_path": "/chat",
            "files_path": "/files?html=1",
        }
    )


@app.get("/health")
async def health() -> JSONResponse:
    if not RUNTIME["ready"]:
        return JSONResponse(
            status_code=503,
            content={
                "status": "starting",
                "version": "3.0.0",
                "phase": RUNTIME["phase"],
                "skip_local_llm": SKIP_LOCAL_LLM,
                "openrouter_key_set": bool(OPENROUTER_API_KEY),
                "tunnel_mode": RUNTIME["tunnel_mode"],
                "tunnel_ready": RUNTIME["tunnel_ready"],
                "tunnel_phase": RUNTIME["tunnel_phase"],
                "tunnel_url": RUNTIME["tunnel_url"],
                "error": RUNTIME["error"],
            },
        )
    return JSONResponse(
        status_code=200,
        content={
            "status": "ok",
            "version": "3.0.0",
            "skip_local_llm": SKIP_LOCAL_LLM,
            "local_llm_ready": RUNTIME["local_llm_ready"],
            "openrouter_key_set": bool(OPENROUTER_API_KEY),
            "openrouter_default_model": OPENROUTER_DEFAULT_MODEL,
            "max_tool_rounds_per_turn": MAX_TOOL_ROUNDS_PER_TURN,
            "gpu_profile": RUNTIME["gpu_profile"],
            "gpu_name": RUNTIME["gpu_name"],
            "ctx": RUNTIME["chosen_ctx"],
            "browser_ready": RUNTIME["browser_ready"],
            "tunnel_mode": RUNTIME["tunnel_mode"],
            "tunnel_ready": RUNTIME["tunnel_ready"],
            "tunnel_phase": RUNTIME["tunnel_phase"],
            "tunnel_url": RUNTIME["tunnel_url"],
            "tunnel_error": RUNTIME["tunnel_error"],
            "chat_url": (
                f"{RUNTIME['tunnel_url']}/chat" if RUNTIME.get("tunnel_url") else "/chat"
            ),
        },
    )


@app.get("/.well-known/{_path:path}")
async def well_known_not_found(_path: str) -> JSONResponse:
    return JSONResponse(
        status_code=404, content={"error": "OAuth not configured; use Bearer token."}
    )


# ==============================================================================
# /chat Web UI & /api/chat/* Endpoints
# ==============================================================================
@app.get("/chat")
async def chat_ui(request: Request) -> HTMLResponse:
    _remember_request_origin(request)
    return HTMLResponse(
        content=CHAT_HTML,
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/chat/config")
async def api_chat_config(
    request: Request,
    token: Optional[str] = Query(default=None),
    authorization: Optional[str] = Header(default=None),
) -> JSONResponse:
    verify_file_auth(authorization, token)
    _remember_request_origin(request)
    return JSONResponse(
        {
            "version": "3.0.0",
            "skip_local_llm": SKIP_LOCAL_LLM,
            "local_llm_ready": RUNTIME["local_llm_ready"],
            "local_model": f"local:{MODEL_ALIAS}" if RUNTIME["local_llm_ready"] else None,
            "phase": RUNTIME["phase"],
            "openrouter_key_set": bool(OPENROUTER_API_KEY),
            "default_model": _default_chat_model(),
            "max_tool_rounds_per_turn": MAX_TOOL_ROUNDS_PER_TURN,
            "auto_compress_tokens": AUTO_COMPRESS_TOKENS,
            "browser_ready": RUNTIME["browser_ready"],
            "tunnel_url": RUNTIME["tunnel_url"],
            "tunnel_phase": RUNTIME["tunnel_phase"],
            "tools": [t["name"] for t in MCP_TOOLS],
        }
    )


@app.get("/api/chat/models")
async def api_chat_models(
    refresh: bool = Query(default=False),
    token: Optional[str] = Query(default=None),
    authorization: Optional[str] = Header(default=None),
) -> JSONResponse:
    verify_file_auth(authorization, token)
    models: List[Dict[str, str]] = []
    if RUNTIME["local_llm_ready"]:
        models.append({"id": f"local:{MODEL_ALIAS}", "name": f"Local {MODEL_ALIAS} (fast)"})
        models.append({"id": f"local:{THINK_ALIAS}", "name": f"Local {THINK_ALIAS} (thinking)"})

    now = time.time()
    if refresh or (now - MODELS_CACHE["ts"] > 600) or not MODELS_CACHE["models"]:
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(15.0)) as client:
                r = await client.get(f"{OPENROUTER_BASE_URL}/models")
                if r.status_code == 200:
                    raw_list = (r.json() or {}).get("data") or []
                    parsed = [
                        {"id": str(item["id"]), "name": str(item.get("name") or item["id"])}
                        for item in raw_list
                        if item.get("id")
                    ]
                    if parsed:
                        MODELS_CACHE["models"] = parsed
                        MODELS_CACHE["ts"] = now
        except Exception as e:
            log(f"OpenRouter /models fetch failed: {e}")

    or_models = MODELS_CACHE["models"] or [
        {"id": OPENROUTER_DEFAULT_MODEL, "name": OPENROUTER_DEFAULT_MODEL},
        {"id": "openrouter/auto", "name": "OpenRouter Auto"},
        {"id": "anthropic/claude-sonnet-4", "name": "Claude Sonnet 4"},
        {"id": "google/gemini-2.5-pro", "name": "Gemini 2.5 Pro"},
        {"id": "nvidia/nemotron-3.5-lightning:free", "name": "Nemotron 3.5 Lightning (Free, 1M)"},
    ]
    return JSONResponse({"models": models + or_models})


@app.get("/api/chat/sessions")
async def api_list_sessions(
    token: Optional[str] = Query(default=None),
    authorization: Optional[str] = Header(default=None),
) -> JSONResponse:
    verify_file_auth(authorization, token)
    return JSONResponse({"sessions": list_sessions_meta()})


@app.post("/api/chat/sessions")
async def api_create_session(
    request: Request,
    token: Optional[str] = Query(default=None),
    authorization: Optional[str] = Header(default=None),
) -> JSONResponse:
    verify_file_auth(authorization, token)
    try:
        body = await request.json()
    except Exception:
        body = {}
    sess = create_session(
        title=body.get("title") or "New Chat",
        model=body.get("model"),
        system_prompt=body.get("system_prompt"),
    )
    sess["est_tokens"] = estimate_messages_tokens(sess["messages"])
    return JSONResponse(sess)


@app.get("/api/chat/sessions/{session_id}")
async def api_get_session(
    session_id: str,
    token: Optional[str] = Query(default=None),
    authorization: Optional[str] = Header(default=None),
) -> JSONResponse:
    verify_file_auth(authorization, token)
    sess = load_session(session_id)
    sess["est_tokens"] = estimate_messages_tokens(sess["messages"])
    return JSONResponse(sess)


@app.patch("/api/chat/sessions/{session_id}")
async def api_update_session(
    session_id: str,
    request: Request,
    token: Optional[str] = Query(default=None),
    authorization: Optional[str] = Header(default=None),
) -> JSONResponse:
    verify_file_auth(authorization, token)
    sess = load_session(session_id)
    body = await request.json()
    if "title" in body and body["title"]:
        sess["title"] = str(body["title"]).strip()[:80]
    if "model" in body and body["model"]:
        sess["model"] = str(body["model"]).strip()
    if "system_prompt" in body:
        sess["system_prompt"] = str(body["system_prompt"] or "")
    if "max_tool_rounds" in body:
        sess["max_tool_rounds"] = max(1, min(30, int(body["max_tool_rounds"])))
    if "tools_enabled" in body:
        sess["tools_enabled"] = bool(body["tools_enabled"])
    if "auto_compress_tokens" in body:
        sess["auto_compress_tokens"] = max(0, int(body["auto_compress_tokens"]))
    save_session(sess)
    sess["est_tokens"] = estimate_messages_tokens(sess["messages"])
    return JSONResponse(sess)


@app.delete("/api/chat/sessions/{session_id}")
async def api_delete_session(
    session_id: str,
    token: Optional[str] = Query(default=None),
    authorization: Optional[str] = Header(default=None),
) -> JSONResponse:
    verify_file_auth(authorization, token)
    delete_session(session_id)
    return JSONResponse({"deleted": session_id})


@app.post("/api/chat/compress")
async def api_compress_chat(
    request: Request,
    token: Optional[str] = Query(default=None),
    authorization: Optional[str] = Header(default=None),
    x_openrouter_key: Optional[str] = Header(default=None, alias="X-OpenRouter-Key"),
) -> JSONResponse:
    verify_file_auth(authorization, token)
    body = await request.json()
    sid = str(body.get("session_id") or "").strip()
    keep_recent = int(body.get("keep_recent") or COMPRESS_KEEP_RECENT)
    sess = load_session(sid)
    result = await compress_session_messages(
        sess, keep_recent_turns=keep_recent, override_openrouter_key=(x_openrouter_key or "")
    )
    return JSONResponse(result)


@app.post("/api/chat/send")
async def api_chat_send(
    request: Request,
    token: Optional[str] = Query(default=None),
    authorization: Optional[str] = Header(default=None),
    x_openrouter_key: Optional[str] = Header(default=None, alias="X-OpenRouter-Key"),
):
    verify_file_auth(authorization, token)
    _remember_request_origin(request)
    body = await request.json()
    sid = str(body.get("session_id") or "").strip()
    user_text = str(body.get("message") or "").strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="message is required")

    sess = load_session(sid)
    if body.get("model"):
        sess["model"] = str(body["model"]).strip()
    if body.get("max_tool_rounds") is not None:
        sess["max_tool_rounds"] = max(1, min(30, int(body["max_tool_rounds"])))
    if body.get("tools_enabled") is not None:
        sess["tools_enabled"] = bool(body["tools_enabled"])

    max_rounds = max(1, min(30, int(sess.get("max_tool_rounds") or MAX_TOOL_ROUNDS_PER_TURN)))
    tools_enabled = bool(sess.get("tools_enabled", True)) and bool(OPENAI_TOOLS)
    or_override = (x_openrouter_key or "").strip()

    endpoint, eff_model, headers, backend = _resolve_backend(sess["model"], or_override)

    async def event_stream():
        queue: asyncio.Queue = asyncio.Queue(maxsize=SSE_QUEUE_MAXSIZE)
        sentinel = object()

        async def emit(event: str, data: Dict[str, Any]) -> None:
            await asyncio.wait_for(queue.put(_sse_frame(event, data)), timeout=30.0)

        async def run_agent() -> None:
            tool_rounds_done = 0
            try:
                auto_thresh = int(sess.get("auto_compress_tokens") or 0)
                cur_est = estimate_messages_tokens(sess["messages"])
                if auto_thresh > 0 and cur_est >= auto_thresh and len(sess["messages"]) >= 6:
                    await emit("status", {"text": "Auto-compressing older chat…"})
                    try:
                        comp = await compress_session_messages(
                            sess,
                            keep_recent_turns=COMPRESS_KEEP_RECENT,
                            override_openrouter_key=or_override,
                        )
                        if comp.get("compressed"):
                            await emit("auto_compressed", comp)
                    except Exception as ce:
                        log(f"Auto-compress skipped due to error: {ce}")

                if not sess["messages"] or sess.get("title") in ("New Chat", "Untitled"):
                    sess["title"] = user_text.splitlines()[0][:52].strip() or "New Chat"
                sess["messages"].append({"role": "user", "content": user_text, "ts": time.time()})
                save_session(sess)

                while True:
                    api_msgs = _build_api_messages(sess)
                    payload: Dict[str, Any] = {
                        "model": eff_model,
                        "messages": api_msgs,
                        "stream": True,
                    }
                    if tools_enabled:
                        payload["tools"] = OPENAI_TOOLS
                        payload["tool_choice"] = "auto"
                    if backend == "local":
                        payload, _ = _prepare_qwen4_payload(payload)

                    await emit(
                        "status",
                        {
                            "text": (
                                f"Thinking ({eff_model})…"
                                if tool_rounds_done == 0
                                else f"Round {tool_rounds_done}/{max_rounds}: thinking ({eff_model})…"
                            )
                        },
                    )
                    asst = await _stream_llm_round(endpoint, headers, payload, emit)

                    stored_asst: Dict[str, Any] = {
                        "role": "assistant",
                        "content": asst["content"],
                        "ts": time.time(),
                    }
                    if asst["reasoning"]:
                        stored_asst["reasoning"] = asst["reasoning"]
                    if asst["tool_calls"]:
                        stored_asst["tool_calls"] = asst["tool_calls"]
                    sess["messages"].append(stored_asst)
                    save_session(sess)

                    if not asst["tool_calls"] or not tools_enabled:
                        break

                    tool_rounds_done += 1
                    for tc in asst["tool_calls"]:
                        tc_id = tc["id"]
                        fn = tc.get("function") or {}
                        t_name = str(fn.get("name") or "")
                        raw_args = str(fn.get("arguments") or "{}")
                        try:
                            parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                            if not isinstance(parsed_args, dict):
                                parsed_args = {}
                        except Exception:
                            parsed_args = {}

                        await emit(
                            "tool_start",
                            {
                                "id": tc_id,
                                "name": t_name,
                                "arguments": raw_args,
                                "round": tool_rounds_done,
                                "max_rounds": max_rounds,
                            },
                        )

                        t0 = time.time()
                        log(f"CHAT tool start session={sess['id']} round={tool_rounds_done}/{max_rounds} tool={t_name}")
                        output, is_err = await asyncio.to_thread(execute_mcp_tool, t_name, parsed_args)
                        elapsed_ms = int((time.time() - t0) * 1000)
                        log(
                            f"CHAT tool done session={sess['id']} tool={t_name} "
                            f"is_err={is_err} chars={len(output)} elapsed_ms={elapsed_ms}"
                        )

                        sess["messages"].append(
                            {
                                "role": "tool",
                                "tool_call_id": tc_id,
                                "name": t_name,
                                "content": output,
                                "is_error": is_err,
                                "ts": time.time(),
                            }
                        )
                        save_session(sess)

                        await emit(
                            "tool_result",
                            {
                                "id": tc_id,
                                "name": t_name,
                                "arguments": raw_args,
                                "output": output,
                                "is_error": is_err,
                                "elapsed_ms": elapsed_ms,
                            },
                        )

                    if tool_rounds_done >= max_rounds:
                        await emit("status", {"text": f"Reached {max_rounds}-round cap — summarizing checkpoint…"})
                        summary_msgs = _build_api_messages(sess) + [
                            {
                                "role": "user",
                                "content": (
                                    f"[System Notice: Tool-call cap ({max_rounds} rounds) reached for this turn. "
                                    "Do NOT call any more tools. Write a concise 3-5 line checkpoint summary of what "
                                    "you completed and what remains so the user can tap Compress or Continue.]"
                                ),
                            }
                        ]
                        cap_payload: Dict[str, Any] = {
                            "model": eff_model,
                            "messages": summary_msgs,
                            "stream": True,
                            "tools": OPENAI_TOOLS,
                            "tool_choice": "none",
                        }
                        if backend == "local":
                            cap_payload, _ = _prepare_qwen4_payload(cap_payload)
                        try:
                            cap_asst = await _stream_llm_round(endpoint, headers, cap_payload, emit)
                            if cap_asst["content"]:
                                sess["messages"].append(
                                    {
                                        "role": "assistant",
                                        "content": cap_asst["content"],
                                        "ts": time.time(),
                                    }
                                )
                                save_session(sess)
                        except Exception as cap_err:
                            log(f"Checkpoint summary call failed ({cap_err}); pausing cleanly.")

                        await emit("round_cap", {"rounds": tool_rounds_done, "max_rounds": max_rounds})
                        break

                await emit(
                    "done",
                    {
                        "rounds": tool_rounds_done,
                        "est_tokens": estimate_messages_tokens(sess["messages"]),
                        "title": sess["title"],
                    },
                )
            except asyncio.CancelledError:
                log(f"CHAT stream cancelled by client session={sess['id']}")
                raise
            except Exception as e:
                log(f"CHAT stream error session={sess['id']}: {type(e).__name__}: {e}")
                try:
                    await emit("error", {"message": f"{type(e).__name__}: {e}"})
                    await emit(
                        "done",
                        {
                            "rounds": tool_rounds_done,
                            "est_tokens": estimate_messages_tokens(sess["messages"]),
                            "title": sess["title"],
                        },
                    )
                except Exception:
                    pass
            finally:
                try:
                    queue.put_nowait(sentinel)
                except asyncio.QueueFull:
                    try:
                        await asyncio.wait_for(queue.put(sentinel), timeout=5.0)
                    except Exception:
                        pass

        agent_task = asyncio.create_task(run_agent())
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=SSE_KEEPALIVE_SEC)
                except asyncio.TimeoutError:
                    if await request.is_disconnected():
                        break
                    yield b": keepalive\n\n"
                    continue
                if item is sentinel:
                    break
                yield item
        finally:
            if not agent_task.done():
                agent_task.cancel()
            try:
                await agent_task
            except asyncio.CancelledError:
                pass

    return StreamingResponse(
        event_stream(),
        status_code=200,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "close",
        },
    )


# ==============================================================================
# Token-Protected /files Browser & Range-Streaming Download Routes
# ==============================================================================
def _collect_workspace_files(
    subdir: str = "",
    ext_filter: str = "",
    recursive: bool = True,
    limit: int = 200,
) -> List[Dict[str, Any]]:
    base_dir, _ = _resolve_workspace_safe(subdir)
    if not base_dir.exists() or not base_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Directory not found: {subdir or '/'}")

    exts = {
        (e.strip().lower() if e.strip().startswith(".") else "." + e.strip().lower())
        for e in ext_filter.split(",")
        if e.strip()
    }
    ws_root = WORKSPACE_DIR.resolve()
    items: List[Dict[str, Any]] = []
    skip_dirs = {"node_modules", ".git", "__pycache__", ".cache", ".chat_sessions"}

    if recursive:
        for cur_root, dirnames, filenames in os.walk(base_dir):
            dirnames[:] = [d for d in dirnames if d not in skip_dirs]
            for fn in filenames:
                p = Path(cur_root) / fn
                if exts and p.suffix.lower() not in exts:
                    continue
                try:
                    st = p.stat()
                    rel = p.resolve().relative_to(ws_root).as_posix()
                except Exception:
                    continue
                items.append(
                    {
                        "path": rel,
                        "name": fn,
                        "size_bytes": st.st_size,
                        "size_mb": round(st.st_size / (1024 * 1024), 2),
                        "mtime": int(st.st_mtime),
                        "preview_url": _build_file_download_url(rel, download=False),
                        "download_url": _build_file_download_url(rel, download=True),
                    }
                )
    else:
        for p in sorted(base_dir.iterdir(), key=lambda x: x.name):
            if not p.is_file():
                continue
            if exts and p.suffix.lower() not in exts:
                continue
            try:
                st = p.stat()
                rel = p.resolve().relative_to(ws_root).as_posix()
            except Exception:
                continue
            items.append(
                {
                    "path": rel,
                    "name": p.name,
                    "size_bytes": st.st_size,
                    "size_mb": round(st.st_size / (1024 * 1024), 2),
                    "mtime": int(st.st_mtime),
                    "preview_url": _build_file_download_url(rel, download=False),
                    "download_url": _build_file_download_url(rel, download=True),
                }
            )

    items.sort(key=lambda x: x["mtime"], reverse=True)
    return items[:limit]


def _render_files_html(items: List[Dict[str, Any]], subdir: str, ext_filter: str) -> str:
    rows = []
    for it in items:
        rel_esc = html_lib.escape(it["path"])
        prev_esc = html_lib.escape(it["preview_url"], quote=True)
        dl_esc = html_lib.escape(it["download_url"], quote=True)
        rows.append(
            f"<li><div class='p'>{rel_esc}</div>"
            f"<div class='m'>{it['size_mb']:.2f} MB — "
            f"<a href='{prev_esc}'>Preview</a> · <a href='{dl_esc}'>Download</a></div></li>"
        )
    body = "".join(rows) or "<li class='m'>No matching files in /workspace yet.</li>"
    title = html_lib.escape(f"/workspace/{subdir}".rstrip("/"))
    filt = f" (filter: {html_lib.escape(ext_filter)})" if ext_filter else ""
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>Files — {title}</title>"
        "<style>body{background:#0f1115;color:#e6edf3;font-family:-apple-system,sans-serif;padding:16px;margin:0}"
        "h2{font-size:18px;margin:0 0 12px}ul{list-style:none;padding:0;margin:0}"
        "li{padding:12px;margin-bottom:8px;background:#161b22;border-radius:10px;border:1px solid #262c36}"
        ".p{font-size:14px;word-break:break-all;font-weight:600}.m{font-size:13px;color:#8b949e;margin-top:6px}"
        "a{color:#58a6ff;text-decoration:none;font-weight:600}</style></head><body>"
        f"<h2>{title}{filt} ({len(items)})</h2><ul>{body}</ul></body></html>"
    )


@app.get("/files")
async def list_workspace_files(
    request: Request,
    subdir: str = Query(default=""),
    ext: str = Query(default=""),
    recursive: bool = Query(default=True),
    html: bool = Query(default=False),
    token: Optional[str] = Query(default=None),
    authorization: Optional[str] = Header(default=None),
):
    verify_file_auth(authorization, token)
    _remember_request_origin(request)
    items = _collect_workspace_files(subdir=subdir, ext_filter=ext, recursive=recursive)
    if html:
        return HTMLResponse(_render_files_html(items, subdir, ext))
    return JSONResponse({"workspace": str(WORKSPACE_DIR), "count": len(items), "files": items})


@app.get("/files/{file_path:path}")
async def serve_workspace_file(
    file_path: str,
    download: bool = Query(default=False),
    token: Optional[str] = Query(default=None),
    authorization: Optional[str] = Header(default=None),
):
    verify_file_auth(authorization, token)
    target, _ = _resolve_workspace_safe(file_path)
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {file_path}")
    if target.is_dir():
        raise HTTPException(status_code=400, detail="Path is a directory; use /files?subdir=...")

    media_type, _ = mimetypes.guess_type(str(target))
    media_type = media_type or "application/octet-stream"
    if download:
        return FileResponse(path=str(target), media_type=media_type, filename=target.name)
    return FileResponse(path=str(target), media_type=media_type)


# ==============================================================================
# OpenAI-Compatible /v1/* Proxy (Local Qwen4 or OpenRouter Passthrough)
# ==============================================================================
@app.get("/v1/models")
async def list_models(authorization: Optional[str] = Header(default=None)) -> JSONResponse:
    verify_api_auth(authorization)
    now = int(time.time())
    data = []
    if RUNTIME["local_llm_ready"]:
        data.append({"id": RUNTIME["served_model"], "object": "model", "created": now, "owned_by": "salad-local"})
        data.append({"id": RUNTIME["think_model"], "object": "model", "created": now, "owned_by": "salad-local"})
    if OPENROUTER_API_KEY:
        data.append({"id": OPENROUTER_DEFAULT_MODEL, "object": "model", "created": now, "owned_by": "openrouter"})
    if not data:
        raise HTTPException(status_code=503, detail=f"Model still loading: {RUNTIME['phase']}")
    return JSONResponse({"object": "list", "data": data})


def _prepare_qwen4_payload(body: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    requested_model = str(body.get("model", ""))
    use_think = requested_model.endswith("-think")

    body["model"] = RUNTIME["served_model"]
    ctk = dict(body.get("chat_template_kwargs") or {})
    ctk.setdefault("enable_thinking", use_think)
    if use_think:
        ctk.setdefault("preserve_thinking", True)
    body["chat_template_kwargs"] = ctk

    if FORCE_REPEAT_PENALTY_ONE:
        body["repeat_penalty"] = 1.0
        body.pop("repetition_penalty", None)
    else:
        body.setdefault("repeat_penalty", 1.0)
    body.setdefault("top_k", 20)
    body.setdefault("min_p", 0.0)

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
        body.setdefault("presence_penalty", 0.5 if body.get("tools") else 1.5)

    if USE_LOOPGUARD_TEMPLATE and isinstance(body.get("messages"), list) and body.get("tools"):
        msgs = body["messages"]
        guard = (
            "Continue chaining tool calls until the task is completely finished. "
            "Do not stop after a single tool result unless you need user input."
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
    raw_body = await request.json()
    requested_model = str(raw_body.get("model") or _default_chat_model())

    upstream_url, eff_model, up_headers, backend = _resolve_backend(requested_model)
    if backend == "local":
        body, use_think = _prepare_qwen4_payload(raw_body)
    else:
        body = {**raw_body, "model": eff_model}
        use_think = False

    has_tools = bool(body.get("tools"))
    n_msgs = len(body.get("messages") or [])
    last_role = body["messages"][-1].get("role") if n_msgs else "none"
    req_id = uuid.uuid4().hex[:6]
    stream = bool(body.get("stream", False))
    timeout = httpx.Timeout(connect=10.0, read=UPSTREAM_READ_TIMEOUT, write=30.0, pool=10.0)

    log(
        f"[{req_id}] /v1 start (backend={backend}, model={eff_model}, stream={stream}, "
        f"tools={has_tools}, msgs={n_msgs}, last_role={last_role})"
    )

    if not stream:
        t0 = time.time()
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(upstream_url, headers=up_headers, json=body)
            log(f"[{req_id}] /v1 done (non-stream) http={resp.status_code} elapsed={time.time() - t0:.1f}s")
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "application/json"),
                headers={"Connection": "close"},
            )
        except Exception as e:
            log(f"[{req_id}] Non-stream upstream error: {type(e).__name__}: {e}")
            raise HTTPException(status_code=502, detail=f"Upstream error ({type(e).__name__}): {e}")

    async def iter_upstream():
        client = httpx.AsyncClient(timeout=timeout)
        queue: asyncio.Queue = asyncio.Queue(maxsize=SSE_QUEUE_MAXSIZE)
        sentinel = object()
        t0 = time.time()

        async def _enqueue(payload: bytes) -> None:
            await asyncio.wait_for(queue.put(payload), timeout=30.0)

        async def pump() -> None:
            resp: Optional[httpx.Response] = None
            text_buf = ""
            saw_tool_calls = False
            saw_done = False
            finish_reason = "unknown"
            ttft: Optional[float] = None

            try:
                req = client.build_request("POST", upstream_url, headers=up_headers, json=body)
                resp = await client.send(req, stream=True)
                if resp.status_code != 200:
                    err_bytes = await resp.aread()
                    err_text = err_bytes.decode("utf-8", errors="replace")[:2000]
                    log(f"[{req_id}] Upstream HTTP {resp.status_code}: {err_text}")
                    err_payload = {
                        "error": {
                            "message": err_text or f"Upstream HTTP {resp.status_code}",
                            "code": resp.status_code,
                        }
                    }
                    await _enqueue(f"data: {json.dumps(err_payload)}\n\n".encode("utf-8"))
                    await _enqueue(b"data: [DONE]\n\n")
                    saw_done = True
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
                                if data_str == "[DONE]":
                                    saw_done = True
                                elif data_str:
                                    try:
                                        obj = json.loads(data_str)
                                        ch = (obj.get("choices") or [{}])[0]
                                        delta = ch.get("delta") or {}
                                        if ch.get("finish_reason"):
                                            finish_reason = str(ch["finish_reason"])
                                        if delta.get("tool_calls"):
                                            saw_tool_calls = True
                                            if ttft is None:
                                                ttft = time.time() - t0
                                        if delta.get("content"):
                                            if ttft is None:
                                                ttft = time.time() - t0
                                            text_buf = (text_buf + str(delta["content"]))[-2000:]
                                    except Exception:
                                        pass

                        await _enqueue((raw_frame + "\n\n").encode("utf-8"))

                        if ENABLE_LOOP_BREAKER and not saw_tool_calls and detect_degenerate_loop(text_buf):
                            finish_reason = "loop_breaker"
                            stop_chunk = {
                                "id": f"chatcmpl-loop-{req_id}",
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": eff_model,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            }
                            await _enqueue(f"data: {json.dumps(stop_chunk)}\n\n".encode("utf-8"))
                            await _enqueue(b"data: [DONE]\n\n")
                            saw_done = True
                            return
                    else:
                        event_lines.append(line)

                if event_lines:
                    if any(el.strip() == "data: [DONE]" for el in event_lines):
                        saw_done = True
                    await _enqueue(("\n".join(event_lines) + "\n\n").encode("utf-8"))

                if not saw_done:
                    await _enqueue(b"data: [DONE]\n\n")
            except asyncio.CancelledError:
                finish_reason = "client_cancelled"
                raise
            except Exception as e:
                finish_reason = "stream_error"
                log(f"[{req_id}] Upstream stream error ({type(e).__name__}): {e}")
                err_payload = {
                    "error": {
                        "message": f"Upstream error ({type(e).__name__}): {e}",
                        "type": "upstream_error",
                    }
                }
                try:
                    await _enqueue(f"data: {json.dumps(err_payload)}\n\n".encode("utf-8"))
                    await _enqueue(b"data: [DONE]\n\n")
                except Exception:
                    pass
            finally:
                ttft_s = f"{ttft:.1f}s" if ttft is not None else "none"
                log(
                    f"[{req_id}] /v1 done (backend={backend}, think={use_think}) "
                    f"finish={finish_reason} ttft={ttft_s} elapsed={time.time() - t0:.1f}s"
                )
                if resp is not None:
                    await resp.aclose()
                await client.aclose()
                if finish_reason != "client_cancelled":
                    try:
                        queue.put_nowait(sentinel)
                    except asyncio.QueueFull:
                        try:
                            await asyncio.wait_for(queue.put(sentinel), timeout=10.0)
                        except Exception:
                            pass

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
            "Connection": "close",
        },
    )


# ==============================================================================
# Optional MCP JSON-RPC Endpoint (/mcp)
# ==============================================================================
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
                    "serverInfo": {"name": "salad-ai-chat", "version": "3.0.0"},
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
        t_mcp = time.time()
        target_hint = str(
            tool_args.get("command")
            or tool_args.get("path")
            or tool_args.get("url")
            or tool_args.get("job_id")
            or ""
        )[:80].replace("\n", " ")
        log(f"MCP start tool={tool_name} target={target_hint!r}")
        output, is_err = await asyncio.to_thread(execute_mcp_tool, tool_name, tool_args)
        log(
            f"MCP done tool={tool_name} is_err={is_err} chars={len(output)} "
            f"elapsed_ms={(time.time() - t_mcp) * 1000:.0f}"
        )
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
    _remember_request_origin(request)
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
        )

    headers: Dict[str, str] = {"Connection": "close"}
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
    uvicorn.run(
        app,
        host=HOST,
        port=PORT,
        log_level="info",
        timeout_keep_alive=UVICORN_KEEPALIVE_SEC,
    )
