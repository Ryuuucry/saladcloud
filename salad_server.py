#!/usr/bin/env python3
"""salad_server.py — AtomicChat Qwen4-35B-A3B Uncensored (GSQ/RCO) + MCP + Skills + Cloudflare Tunnel + /files (v2.7.1).

Ready-to-paste SaladCloud gateway for RTX 5090 (32 GB), RTX 3090/4090 (24 GB), and 48 GB+ GPUs:
- Targets AtomicChat/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF (v6 + shared rank-8 Repair LoRA)
- Auto GPU & disk-aware variant selection (IQ3_S-GSQ on 24 GB, IQ4_XS-GSQ on 32 GB, Q4_K_M-GSQ on 48 GB+)
- PLE CPU offload (-ot per_layer_token_embd=CPU), smart lazy-mmap RAM threshold, optional MTP
- Exposes fast (`qwen4-35b-a3b`) and thinking (`qwen4-35b-a3b-think`) OpenAI /v1 aliases
- Uvicorn timeout_keep_alive=120, SSE Queue maxsize=512, 30s put timeout, non-dropping sentinel close
- 120s upstream read timeout + Turn start / TTFT / Turn done + MCP start/done latency logging
- Safe bash -c execution with start_new_session/killpg + 12,000-char head+tail output capping
- Non-crashing IMDS reallocate (never os._exit(1) on HTTP 500)
- Background auto-installer for BOTH skill suites (individually toggleable via env vars):
  1) artemnovitckii/claude-animation-skills (`INSTALL_ANIMATION_SKILLS`, optional `ANIMATION_SKILLS_VOICE`)
  2) JosuaZxz/ricks-clip-skill + Blender 5.2 LTS (`INSTALL_RICKS_SKILL`, `BLENDER_VERSION`, `FISH_API_KEY`)
- Shared system prerequisites (git, ffmpeg, Node.js 22 LTS, Chromium/Playwright + GL/EGL/libass libs)
- Async background job MCP tools (`start_job`, `check_job`, `stop_job`, `list_jobs`) to bypass 100s Gateway timeout
- Token-protected `/files` & `/files/{path}` MP4/PNG download & Safari Range-streaming routes + `get_download_url` & `list_skills`
- Built-in Cloudflare Tunnel (`cloudflared`) supervisor: zero-config Quick Tunnel (`trycloudflare.com`) or Named Tunnel (`CLOUDFLARE_TUNNEL_TOKEN`)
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

ENABLE_WORKSPACE_MCP = env_bool("ENABLE_WORKSPACE_MCP", True)
USE_CLOAKBROWSER = env_bool("USE_CLOAKBROWSER", True)
CLOAKBROWSER_LICENSE_KEY = os.getenv("CLOAKBROWSER_LICENSE_KEY", "").strip()
CLOAKBROWSER_HUMANIZE = env_bool("CLOAKBROWSER_HUMANIZE", True)
CLOAKBROWSER_GEOIP = env_bool("CLOAKBROWSER_GEOIP", False)
INSTALL_BROWSER = env_bool("INSTALL_BROWSER", True)

# Skill Suite 1: artemnovitckii/claude-animation-skills (16 reel/animation skills)
INSTALL_ANIMATION_SKILLS = env_bool("INSTALL_ANIMATION_SKILLS", True)
ANIMATION_SKILLS_VOICE = env_bool("ANIMATION_SKILLS_VOICE", False)
ANIMATION_SKILLS_IPV4 = env_bool("ANIMATION_SKILLS_IPV4", True)
ANIMATION_SKILLS_REPO = os.getenv(
    "ANIMATION_SKILLS_REPO", "https://github.com/artemnovitckii/claude-animation-skills.git"
).strip()
ANIMATION_SKILLS_DIR = Path(
    os.getenv("ANIMATION_SKILLS_DIR", "/workspace/claude-animation-skills")
)

# Skill Suite 2: JosuaZxz/ricks-clip-skill (Blender 5.2 GPU + Remotion pipeline)
INSTALL_RICKS_SKILL = env_bool("INSTALL_RICKS_SKILL", True)
RICKS_REPO_URL = os.getenv(
    "RICKS_REPO_URL", "https://github.com/JosuaZxz/ricks-clip-skill.git"
).strip()
RICKS_DIR = Path(os.getenv("RICKS_DIR", "/workspace/ricks-clip-skill"))
BLENDER_VERSION = os.getenv("BLENDER_VERSION", "5.2.6").strip()
BLENDER_URL = os.getenv("BLENDER_URL", "").strip()

# Cloudflare Tunnel (bypasses SaladCloud Gateway socket resets / errno 54)
ENABLE_CLOUDFLARED = env_bool("ENABLE_CLOUDFLARED", True)
CLOUDFLARE_TUNNEL_TOKEN = os.getenv("CLOUDFLARE_TUNNEL_TOKEN", "").strip()
CLOUDFLARED_PROTOCOL = os.getenv("CLOUDFLARED_PROTOCOL", "http2").strip().lower()
CLOUDFLARED_BIN_URL = os.getenv("CLOUDFLARED_BIN_URL", "").strip()
CLOUDFLARED_ORIGIN_URL = os.getenv("CLOUDFLARED_ORIGIN_URL", "").strip()

THINK_HARD_BUDGET = max(0, int(os.getenv("THINK_HARD_BUDGET", "1024")))
SSE_KEEPALIVE_SEC = env_float(("KEEPALIVE_INTERVAL", "SSE_KEEPALIVE_SEC"), 10.0)
SSE_QUEUE_MAXSIZE = max(64, int(os.getenv("SSE_QUEUE_MAXSIZE", "512")))
UPSTREAM_READ_TIMEOUT = env_float(("UPSTREAM_READ_TIMEOUT",), 120.0)
UVICORN_KEEPALIVE_SEC = max(15, int(os.getenv("UVICORN_KEEPALIVE_SEC", "120")))
MIN_FREE_VRAM_MIB = int(os.getenv("MIN_FREE_VRAM_MIB", "600"))

AUTO_REALLOCATE = env_bool("AUTO_REALLOCATE", True)
MIN_DOWNLOAD_MBPS = float(os.getenv("MIN_DOWNLOAD_MBPS", "15.0"))
MCP_MAX_OUTPUT_CHARS = max(512, int(os.getenv("MCP_MAX_OUTPUT_CHARS", "12000")))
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
JOBS_DIR = Path(os.getenv("JOBS_DIR", "/tmp/jobs"))
LLAMA_LOG_PATH = Path("/tmp/llama_server.log")
CLOUDFLARED_LOG_PATH = Path("/tmp/cloudflared.log")

SYS_INSTALL_LOCK = threading.Lock()
JOBS_LOCK = threading.Lock()
JOBS: Dict[str, Dict[str, Any]] = {}
TUNNEL_STOP_EVENT = threading.Event()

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
    "anim_skills_ready": False,
    "anim_skills_phase": "disabled" if not INSTALL_ANIMATION_SKILLS else "pending",
    "anim_skills_error": None,
    "anim_skills_voice": ANIMATION_SKILLS_VOICE,
    "ricks_ready": False,
    "ricks_phase": "disabled" if not INSTALL_RICKS_SKILL else "pending",
    "ricks_error": None,
    "blender_version": None,
    "node_version": None,
    "ffmpeg_ready": False,
    "fish_api_key_set": bool(os.getenv("FISH_API_KEY", "").strip()),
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
# Hugging Face Model & Repair LoRA Download with Speed Watchdog
# ==============================================================================
def fetch_hf_repo_files(repo_id: str) -> List[str]:
    api_url = f"https://huggingface.co/api/models/{repo_id}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "salad-qwen4-server/2.7.1"})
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
            url, method="HEAD", headers={"User-Agent": "salad-qwen4-server/2.7.1"}
        )
        with urllib.request.urlopen(head_req, timeout=20) as hresp:
            total_bytes = int(hresp.headers.get("Content-Length", "0"))
    except Exception:
        pass

    if dest.exists() and total_bytes > 0 and dest.stat().st_size == total_bytes:
        log(f"Using cached file: {dest.name} ({total_bytes / 1e9:.2f} GB)")
        return dest

    set_phase(f"Downloading {dest.name} ({total_bytes / 1e9:.2f} GB)...")
    req = urllib.request.Request(url, headers={"User-Agent": "salad-qwen4-server/2.7.1"})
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
# Shared Background Installers: CloakBrowser + Animation Skills + Ricks Skill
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


def _build_blender_candidate_urls(version: str, custom_url: str = "") -> List[Tuple[str, str]]:
    """Returns ordered list of (version_label, url) candidates for Blender 5.2 LTS Linux x64."""
    if custom_url:
        return [(version or "custom", custom_url)]

    versions: List[str] = []
    for v in (version, "5.2.6", "5.2.5", "5.2.3"):
        v = (v or "").strip()
        if v and v not in versions:
            versions.append(v)

    urls: List[Tuple[str, str]] = []
    for v in versions:
        parts = v.split(".")
        mm = f"{parts[0]}.{parts[1]}" if len(parts) >= 2 else "5.2"
        tar_name = f"blender-{v}-linux-x64.tar.xz"
        urls.append((v, f"https://mirror.blender.org/release/Blender{mm}/{tar_name}"))
        urls.append((v, f"https://download.blender.org/release/Blender{mm}/{tar_name}"))
    return urls


def _install_blender_52() -> str:
    existing = _cmd_first_line(["blender", "--version"])
    if existing and "5.2" in existing:
        log(f"Blender already installed: {existing}")
        return existing

    candidates = _build_blender_candidate_urls(BLENDER_VERSION, BLENDER_URL)
    tar_path = Path("/tmp/blender-5.2-linux-x64.tar.xz")
    last_err: Optional[str] = None

    for ver_label, url in candidates:
        log(f"Downloading Blender {ver_label} from {url} ...")
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) salad-qwen4-server/2.7.1"},
            )
            with urllib.request.urlopen(req, timeout=90) as resp, open(tar_path, "wb") as out:
                if getattr(resp, "status", 200) != 200:
                    raise RuntimeError(f"HTTP {resp.status}")
                shutil.copyfileobj(resp, out, length=4 * 1024 * 1024)

            if tar_path.stat().st_size < 50_000_000:
                raise RuntimeError(f"Archive too small ({tar_path.stat().st_size} bytes)")

            subprocess.run(["tar", "-xf", str(tar_path), "-C", "/opt"], check=True, timeout=180)
            tar_path.unlink(missing_ok=True)

            extracted_dirs = sorted(
                Path("/opt").glob("blender-5.2*-linux-x64"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if not extracted_dirs:
                extracted_dirs = sorted(
                    Path("/opt").glob("blender-*"),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
            if not extracted_dirs:
                raise RuntimeError("Extracted Blender directory not found under /opt")

            blender_bin = extracted_dirs[0] / "blender"
            link_path = Path("/usr/local/bin/blender")
            if link_path.exists() or link_path.is_symlink():
                link_path.unlink()
            link_path.symlink_to(blender_bin)

            ver_line = _cmd_first_line([str(link_path), "--version"]) or f"Blender {ver_label}"
            log(f"Blender installed: {ver_line} ({blender_bin})")
            return ver_line
        except Exception as e:
            last_err = f"{url}: {e}"
            log(f"Blender attempt failed ({ver_label}): {e}")
            tar_path.unlink(missing_ok=True)

    raise RuntimeError(f"Failed to install Blender 5.2 LTS. Last error: {last_err}")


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
        log(f"CloakBrowser install failed (LLM + workspace MCP still active): {e}")


def _ensure_shared_video_prereqs() -> None:
    """Installs shared system packages (git, ffmpeg, Node 22 LTS, Chromium/Playwright + GL/EGL/libass)."""
    log("Video skills: installing shared prerequisites (git, ffmpeg, Node 22 LTS, Chromium/GL libs)...")
    with SYS_INSTALL_LOCK:
        subprocess.run(
            [
                "bash",
                "-c",
                "set -e; apt-get update -qq; "
                "apt-get install -y -qq "
                "git ffmpeg xz-utils gnupg xvfb "
                "libegl1 libgl1 libx11-6 libxxf86vm1 libxfixes3 libxi6 libxkbcommon0 libsm6 libxrender1 "
                "libass9 libnss3 libatk1.0-0 libatk-bridge2.0-0 libcups2 libdrm2 "
                "libxcomposite1 libxdamage1 libxrandr2 libgbm1 >/dev/null; "
                "(apt-get install -y -qq libasound2t64 || apt-get install -y -qq libasound2) >/dev/null 2>&1 || true",
            ],
            check=True,
            timeout=300,
        )
        RUNTIME["ffmpeg_ready"] = shutil.which("ffmpeg") is not None

        node_ver = _cmd_first_line(["node", "-v"])
        need_node = True
        if node_ver and node_ver.startswith("v"):
            try:
                major = int(node_ver[1:].split(".", 1)[0])
                if major >= 18:
                    need_node = False
            except ValueError:
                pass

        if need_node:
            log("Video skills: installing Node.js 22 LTS...")
            subprocess.run(
                [
                    "bash",
                    "-c",
                    "set -e; /usr/bin/curl -fsSL https://deb.nodesource.com/setup_22.x -o /tmp/ns22.sh "
                    "&& bash /tmp/ns22.sh >/dev/null && apt-get install -y -qq nodejs >/dev/null "
                    "&& rm -f /tmp/ns22.sh",
                ],
                check=True,
                timeout=240,
            )
            node_ver = _cmd_first_line(["node", "-v"])
        RUNTIME["node_version"] = node_ver
        log(f"Video skills: shared prereqs ready (node={node_ver}, ffmpeg={RUNTIME['ffmpeg_ready']})")


def _install_claude_animation_skills() -> None:
    if not INSTALL_ANIMATION_SKILLS:
        RUNTIME["anim_skills_phase"] = "disabled"
        return

    try:
        RUNTIME["anim_skills_error"] = None
        RUNTIME["anim_skills_phase"] = "cloning_repo"
        if not (ANIMATION_SKILLS_DIR / "install.sh").is_file():
            if ANIMATION_SKILLS_DIR.exists():
                shutil.rmtree(ANIMATION_SKILLS_DIR, ignore_errors=True)
            ANIMATION_SKILLS_DIR.parent.mkdir(parents=True, exist_ok=True)
            log(f"claude-animation-skills: cloning {ANIMATION_SKILLS_REPO} -> {ANIMATION_SKILLS_DIR}")
            subprocess.run(
                ["git", "clone", "--depth", "1", ANIMATION_SKILLS_REPO, str(ANIMATION_SKILLS_DIR)],
                check=True,
                timeout=120,
            )
        else:
            log(f"claude-animation-skills: repo already present at {ANIMATION_SKILLS_DIR}")

        RUNTIME["anim_skills_phase"] = (
            "running_install_voice" if ANIMATION_SKILLS_VOICE else "running_install"
        )
        install_cmd = ["./install.sh", "--voice"] if ANIMATION_SKILLS_VOICE else ["./install.sh"]
        env = dict(os.environ)
        if ANIMATION_SKILLS_IPV4:
            env["ANIM_IPV4"] = "1"
        anim_log = Path("/tmp/anim_install.log")
        log(
            f"claude-animation-skills: running {' '.join(install_cmd)} "
            f"(ANIM_IPV4={env.get('ANIM_IPV4', '0')}, log={anim_log})..."
        )
        with open(anim_log, "w", encoding="utf-8") as fh:
            res = subprocess.run(
                install_cmd,
                cwd=str(ANIMATION_SKILLS_DIR),
                env=env,
                stdout=fh,
                stderr=subprocess.STDOUT,
                timeout=900 if ANIMATION_SKILLS_VOICE else 600,
            )
        if res.returncode != 0:
            tail = tail_file(anim_log, lines=20)
            raise RuntimeError(f"install.sh exited {res.returncode}:\n{tail}")

        RUNTIME["anim_skills_ready"] = True
        RUNTIME["anim_skills_phase"] = "ready"
        log(
            f"claude-animation-skills READY | voice={ANIMATION_SKILLS_VOICE} | "
            f"dir={ANIMATION_SKILLS_DIR}"
        )
    except Exception as e:
        RUNTIME["anim_skills_ready"] = False
        RUNTIME["anim_skills_phase"] = "failed"
        RUNTIME["anim_skills_error"] = str(e)
        log(f"claude-animation-skills install failed (LLM + workspace MCP still active): {e}")


def _install_ricks_clip_skill() -> None:
    if not INSTALL_RICKS_SKILL:
        RUNTIME["ricks_phase"] = "disabled"
        return

    try:
        RUNTIME["ricks_error"] = None
        RUNTIME["ricks_phase"] = "installing_blender"
        RUNTIME["blender_version"] = _install_blender_52()

        RUNTIME["ricks_phase"] = "installing_python_deps"
        log("ricks-clip-skill: installing Python deps (numpy, scipy, faster-whisper, requests, pillow)...")
        with SYS_INSTALL_LOCK:
            _pip_install(["numpy", "scipy", "faster-whisper", "requests", "pillow"], timeout=420)

        RUNTIME["ricks_phase"] = "cloning_repo"
        if not (RICKS_DIR / "skills").is_dir():
            if RICKS_DIR.exists():
                shutil.rmtree(RICKS_DIR, ignore_errors=True)
            RICKS_DIR.parent.mkdir(parents=True, exist_ok=True)
            log(f"ricks-clip-skill: cloning {RICKS_REPO_URL} -> {RICKS_DIR}")
            subprocess.run(
                ["git", "clone", "--depth", "1", RICKS_REPO_URL, str(RICKS_DIR)],
                check=True,
                timeout=120,
            )
        else:
            log(f"ricks-clip-skill: repo already present at {RICKS_DIR}")

        RUNTIME["fish_api_key_set"] = bool(os.getenv("FISH_API_KEY", "").strip())
        RUNTIME["ricks_ready"] = True
        RUNTIME["ricks_phase"] = "ready"
        log(
            f"ricks-clip-skill READY | blender={RUNTIME['blender_version']} | "
            f"node={RUNTIME['node_version']} | ffmpeg={RUNTIME['ffmpeg_ready']} | "
            f"fish_api_key_set={RUNTIME['fish_api_key_set']} | dir={RICKS_DIR}"
        )
    except Exception as e:
        RUNTIME["ricks_ready"] = False
        RUNTIME["ricks_phase"] = "failed"
        RUNTIME["ricks_error"] = str(e)
        log(f"ricks-clip-skill install failed (LLM + workspace MCP still active): {e}")


def ensure_skill_suites_ready() -> None:
    """Coordinated background worker installing shared prereqs, then enabled animation skill suites."""
    if not (INSTALL_ANIMATION_SKILLS or INSTALL_RICKS_SKILL):
        return

    try:
        if INSTALL_ANIMATION_SKILLS:
            RUNTIME["anim_skills_phase"] = "installing_system_deps"
        if INSTALL_RICKS_SKILL:
            RUNTIME["ricks_phase"] = "installing_system_deps"
        _ensure_shared_video_prereqs()
    except Exception as e:
        err = f"Shared prerequisites failed: {e}"
        log(err)
        if INSTALL_ANIMATION_SKILLS:
            RUNTIME["anim_skills_phase"] = "failed"
            RUNTIME["anim_skills_error"] = err
        if INSTALL_RICKS_SKILL:
            RUNTIME["ricks_phase"] = "failed"
            RUNTIME["ricks_error"] = err
        return

    # Run claude-animation-skills first (faster setup), then ricks-clip-skill + Blender 5.2
    _install_claude_animation_skills()
    _install_ricks_clip_skill()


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
        headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) salad-qwen4-server/2.7.1"},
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

    # When HOST is "::", prefer IPv6 loopback [::1] first, then fall back to 127.0.0.1
    probes = (
        [(socket.AF_INET6, "::1", f"http://[::1]:{PORT}"), (socket.AF_INET, "127.0.0.1", f"http://127.0.0.1:{PORT}")]
        if ":" in HOST
        else [(socket.AF_INET, "127.0.0.1", f"http://127.0.0.1:{PORT}"), (socket.AF_INET6, "::1", f"http://[::1]:{PORT}")]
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

    # Brief pause so Uvicorn binds PORT before tunnel accepts ingress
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
                                f"  Kelivo Base URL : {t_url}/v1\n"
                                f"  Kelivo MCP URL  : {t_url}/mcp\n"
                                f"  Health Check    : {t_url}/health\n"
                                f"  Safari Files    : {t_url}/files?html=1&ext=.mp4,.png&token=<MCP_TOKEN>\n"
                                "  Note: Quick Tunnels do not officially support SSE; if streaming\n"
                                "  buffers in Kelivo, toggle Stream OFF or set CLOUDFLARE_TUNNEL_TOKEN.\n"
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
# Async Background Jobs Engine (Bypasses SaladCloud's 100s Gateway Timeout)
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
                "next_step": f"Poll with check_job(job_id='{job_id}') every 10-20s until status != 'running'.",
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
        6000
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


def should_use_lazy_mode(ram_gib: float, gguf_path: Path) -> bool:
    """Enables lazy mmap on 24 GiB RAM hosts; keeps 47-64 GiB RAM hosts resident in RAM."""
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
            f"Profile={profile['profile']} | repo={HF_REPO} | variant={effective_variant} | "
            f"ctx_ladder={candidates} | min_free_vram={MIN_FREE_VRAM_MIB} MiB"
        )

        if USE_CLOAKBROWSER:
            threading.Thread(target=ensure_cloakbrowser_ready, daemon=True).start()
        if INSTALL_ANIMATION_SKILLS or INSTALL_RICKS_SKILL:
            threading.Thread(target=ensure_skill_suites_ready, daemon=True).start()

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
# Workspace File Helpers & Skill Discovery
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
    base = (PUBLIC_BASE_URL or RUNTIME.get("detected_base_url") or RUNTIME.get("tunnel_url") or "").rstrip("/")
    return f"{base}/files/{quoted}{qs}"


def discover_installed_skills() -> Dict[str, Any]:
    skills: List[Dict[str, str]] = []
    search_roots = [ANIMATION_SKILLS_DIR / "skills", RICKS_DIR / "skills"]
    if WORKSPACE_DIR.exists():
        for child in sorted(WORKSPACE_DIR.iterdir()):
            cand = child / "skills"
            if cand.is_dir() and cand not in search_roots:
                search_roots.append(cand)

    seen: set = set()
    for root in search_roots:
        if not root.is_dir():
            continue
        for skill_md in sorted(root.rglob("SKILL.md")):
            resolved = str(skill_md.resolve())
            if resolved in seen:
                continue
            seen.add(resolved)
            skill_dir = skill_md.parent
            skills.append(
                {
                    "name": skill_dir.name,
                    "repo": root.parent.name,
                    "skill_dir": str(skill_dir),
                    "skill_md": str(skill_md),
                }
            )

    return {
        "anim_skills_ready": RUNTIME["anim_skills_ready"],
        "anim_skills_phase": RUNTIME["anim_skills_phase"],
        "anim_skills_error": RUNTIME["anim_skills_error"],
        "anim_skills_voice": RUNTIME["anim_skills_voice"],
        "ricks_ready": RUNTIME["ricks_ready"],
        "ricks_phase": RUNTIME["ricks_phase"],
        "ricks_error": RUNTIME["ricks_error"],
        "blender_version": RUNTIME["blender_version"],
        "node_version": RUNTIME["node_version"],
        "ffmpeg_ready": RUNTIME["ffmpeg_ready"],
        "fish_api_key_set": bool(os.getenv("FISH_API_KEY", "").strip()),
        "skills": skills,
    }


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


# ==============================================================================
# MCP Tools (/mcp): Workspace Bash/Files, Async Jobs, File Links, Skills, Browser
# ==============================================================================
def build_mcp_tools() -> List[Dict[str, Any]]:
    tools: List[Dict[str, Any]] = []
    if ENABLE_WORKSPACE_MCP:
        tools.extend(
            [
                {
                    "name": "run_command",
                    "description": (
                        "Execute a short (<60s) bash shell command inside the SaladCloud Linux container. "
                        f"Output is capped at {MCP_MAX_OUTPUT_CHARS:,} chars (head+tail kept). "
                        "For long tasks (Blender renders, 3D build.py renders, npm install, Remotion builds >60s), "
                        "use start_job + check_job instead."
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
                                "description": "Timeout in seconds (default 60, max 90 for gateway safety)",
                            },
                        },
                        "required": ["command"],
                    },
                },
                {
                    "name": "start_job",
                    "description": (
                        "Start a long-running background shell command (Blender 5.2 renders, 3D animation-skills "
                        "build.py renders, npm install, Remotion builds, Whisper alignment) without hitting "
                        "SaladCloud's 100s gateway timeout. Returns a job_id; poll with check_job every 10-20s."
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
                                "description": "Characters of log tail to return (default 6000)",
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
                        "Generate a private, clickable /files download/preview URL for a rendered .mp4, .png, "
                        "or any file inside /workspace so the user can open and save it on iPhone Safari."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "Path inside /workspace (e.g. 'my-short/out/final.mp4' or '/workspace/out.mp4')",
                            },
                            "download": {
                                "type": "boolean",
                                "description": "If true, forces attachment download instead of inline Safari video preview (default false)",
                            },
                        },
                        "required": ["path"],
                    },
                },
                {
                    "name": "list_skills",
                    "description": (
                        "List all installed agent skills across claude-animation-skills and ricks-clip-skill, "
                        "their SKILL.md paths, and Blender 5.2 / Node / FFmpeg / voice / FISH_API_KEY readiness."
                    ),
                    "inputSchema": {"type": "object", "properties": {}},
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

    if name == "list_skills":
        return json.dumps(discover_installed_skills(), indent=2), False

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
# FastAPI App (/health, /files/*, /v1/* proxy, /mcp)
# ==============================================================================
@asynccontextmanager
async def lifespan(_app: FastAPI):
    log(
        f"Config v2.7.1-qwen4: repo={HF_REPO} | variant={RAW_VARIANT} | alias={MODEL_ALIAS} | "
        f"queue_maxsize={SSE_QUEUE_MAXSIZE} | keepalive={SSE_KEEPALIVE_SEC:.1f}s | "
        f"uvicorn_keepalive={UVICORN_KEEPALIVE_SEC}s | read_timeout={UPSTREAM_READ_TIMEOUT:.0f}s | "
        f"mcp_max_chars={MCP_MAX_OUTPUT_CHARS} | repair_lora={USE_REPAIR_LORA} | mtp={ENABLE_MTP} | "
        f"loop_breaker={ENABLE_LOOP_BREAKER} | loopguard={USE_LOOPGUARD_TEMPLATE} | "
        f"think_budget={THINK_HARD_BUDGET} | cloakbrowser={USE_CLOAKBROWSER} | "
        f"anim_skills={INSTALL_ANIMATION_SKILLS} (voice={ANIMATION_SKILLS_VOICE}) | "
        f"ricks_skill={INSTALL_RICKS_SKILL} (blender={BLENDER_VERSION}) | "
        f"cloudflared={ENABLE_CLOUDFLARED} (mode={RUNTIME['tunnel_mode']}, proto={CLOUDFLARED_PROTOCOL})"
    )
    threading.Thread(target=bootstrap_worker, daemon=True).start()
    if ENABLE_CLOUDFLARED:
        threading.Thread(target=run_cloudflared_supervisor, daemon=True).start()
    yield
    stop_cloudflared()
    stop_all_jobs()
    stop_llama_server()


app = FastAPI(
    title="SaladCloud Qwen4-35B-A3B Uncensored + MCP + Animation Skills + Ricks Clip Skill Gateway",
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
        authorization, expected, "Invalid file token (pass ?token=MCP_TOKEN or Bearer header)"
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
            "service": "salad-qwen4-mcp",
            "version": "2.7.1",
            "ready": RUNTIME["ready"],
            "phase": RUNTIME["phase"],
            "hf_repo": HF_REPO,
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
            "anim_skills_ready": RUNTIME["anim_skills_ready"],
            "anim_skills_phase": RUNTIME["anim_skills_phase"],
            "anim_skills_error": RUNTIME["anim_skills_error"],
            "anim_skills_voice": RUNTIME["anim_skills_voice"],
            "ricks_ready": RUNTIME["ricks_ready"],
            "ricks_phase": RUNTIME["ricks_phase"],
            "ricks_error": RUNTIME["ricks_error"],
            "blender_version": RUNTIME["blender_version"],
            "node_version": RUNTIME["node_version"],
            "ffmpeg_ready": RUNTIME["ffmpeg_ready"],
            "fish_api_key_set": bool(os.getenv("FISH_API_KEY", "").strip()),
            "tunnel_mode": RUNTIME["tunnel_mode"],
            "tunnel_ready": RUNTIME["tunnel_ready"],
            "tunnel_phase": RUNTIME["tunnel_phase"],
            "tunnel_url": RUNTIME["tunnel_url"],
            "tunnel_error": RUNTIME["tunnel_error"],
            "model": RUNTIME["served_model"],
            "think_model": RUNTIME["think_model"],
            "ctx": RUNTIME["chosen_ctx"],
            "sse_queue_maxsize": SSE_QUEUE_MAXSIZE,
            "sse_keepalive_sec": SSE_KEEPALIVE_SEC,
            "uvicorn_keepalive_sec": UVICORN_KEEPALIVE_SEC,
            "upstream_read_timeout": UPSTREAM_READ_TIMEOUT,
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
                "anim_skills_phase": RUNTIME["anim_skills_phase"],
                "ricks_phase": RUNTIME["ricks_phase"],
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
            "version": "2.7.1",
            "hf_repo": HF_REPO,
            "gpu_profile": RUNTIME["gpu_profile"],
            "gpu_name": RUNTIME["gpu_name"],
            "variant": RUNTIME["variant"],
            "model": RUNTIME["served_model"],
            "think_model": RUNTIME["think_model"],
            "ctx": RUNTIME["chosen_ctx"],
            "mtp_active": RUNTIME["mtp_active"],
            "lazy_mode_active": RUNTIME["lazy_mode_active"],
            "sse_queue_maxsize": SSE_QUEUE_MAXSIZE,
            "sse_keepalive_sec": SSE_KEEPALIVE_SEC,
            "browser_ready": RUNTIME["browser_ready"],
            "anim_skills_ready": RUNTIME["anim_skills_ready"],
            "anim_skills_phase": RUNTIME["anim_skills_phase"],
            "anim_skills_voice": RUNTIME["anim_skills_voice"],
            "ricks_ready": RUNTIME["ricks_ready"],
            "ricks_phase": RUNTIME["ricks_phase"],
            "blender_version": RUNTIME["blender_version"],
            "node_version": RUNTIME["node_version"],
            "ffmpeg_ready": RUNTIME["ffmpeg_ready"],
            "fish_api_key_set": bool(os.getenv("FISH_API_KEY", "").strip()),
            "tunnel_mode": RUNTIME["tunnel_mode"],
            "tunnel_ready": RUNTIME["tunnel_ready"],
            "tunnel_phase": RUNTIME["tunnel_phase"],
            "tunnel_url": RUNTIME["tunnel_url"],
            "tunnel_error": RUNTIME["tunnel_error"],
        },
    )


@app.get("/.well-known/{_path:path}")
async def well_known_not_found(_path: str) -> JSONResponse:
    return JSONResponse(
        status_code=404, content={"error": "OAuth not configured; use Bearer token."}
    )


# ==============================================================================
# Token-Protected /files Browser & MP4/PNG Range-Streaming Download Routes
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
    skip_dirs = {"node_modules", ".git", "__pycache__", ".cache"}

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
# OpenAI-Compatible /v1/* Proxy (Fast & -think Aliases)
# ==============================================================================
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
    if not RUNTIME["ready"]:
        raise HTTPException(status_code=503, detail=f"Model still loading: {RUNTIME['phase']}")

    raw_body = await request.json()
    body, use_think = _prepare_qwen4_payload(raw_body)
    has_tools = bool(body.get("tools"))
    n_msgs = len(body.get("messages") or [])
    last_role = body["messages"][-1].get("role") if n_msgs else "none"
    req_id = uuid.uuid4().hex[:6]

    upstream_url = f"http://127.0.0.1:{INTERNAL_LLAMA_PORT}/v1/chat/completions"
    stream = bool(body.get("stream", False))
    timeout = httpx.Timeout(connect=10.0, read=UPSTREAM_READ_TIMEOUT, write=30.0, pool=10.0)

    log(
        f"[{req_id}] Turn start (stream={stream}, think={use_think}, "
        f"tools={has_tools}, msgs={n_msgs}, last_role={last_role})"
    )

    if not stream:
        t0 = time.time()
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(upstream_url, json=body)
            log(
                f"[{req_id}] Turn done (non-stream, think={use_think}, tools={has_tools}) "
                f"http={resp.status_code} elapsed={time.time() - t0:.1f}s"
            )
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "application/json"),
                headers={"Connection": "close"},
            )
        except Exception as e:
            log(f"[{req_id}] Non-stream upstream error: {e}")
            raise HTTPException(status_code=502, detail=f"Upstream llama-server error: {e}")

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
            saw_content = False
            saw_reasoning = False
            saw_tool_calls = False
            saw_done = False
            finish_reason = "unknown"
            loop_tripped = False
            ttft: Optional[float] = None

            try:
                req = client.build_request("POST", upstream_url, json=body)
                resp = await client.send(req, stream=True)
                if resp.status_code != 200:
                    err_bytes = await resp.aread()
                    err_text = err_bytes.decode("utf-8", errors="replace")[:2000]
                    log(f"[{req_id}] Upstream llama-server HTTP {resp.status_code}: {err_text}")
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
                                        if delta.get("reasoning_content"):
                                            saw_reasoning = True
                                            if ttft is None:
                                                ttft = time.time() - t0
                                            text_buf = (text_buf + str(delta["reasoning_content"]))[-2000:]
                                        if delta.get("content"):
                                            saw_content = True
                                            if ttft is None:
                                                ttft = time.time() - t0
                                            text_buf = (text_buf + str(delta["content"]))[-2000:]
                                    except Exception:
                                        pass

                        await _enqueue((raw_frame + "\n\n").encode("utf-8"))

                        if ENABLE_LOOP_BREAKER and not saw_tool_calls and detect_degenerate_loop(text_buf):
                            loop_tripped = True
                            finish_reason = "loop_breaker"
                            log(f"[{req_id}] [LOOP_BREAKER] Degenerate repetition detected; closing stream.")
                            stop_chunk = {
                                "id": f"chatcmpl-loop-{req_id}",
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": RUNTIME["served_model"],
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
                    saw_done = True
            except asyncio.CancelledError:
                finish_reason = "client_cancelled"
                raise
            except asyncio.TimeoutError:
                finish_reason = "queue_backpressure_timeout"
                log(f"[{req_id}] SSE queue backpressure timeout (client stopped reading).")
            except Exception as e:
                finish_reason = "stream_error"
                log(f"[{req_id}] Upstream llama-server stream error: {e}")
                err_payload = {
                    "error": {"message": f"Upstream llama-server error: {e}", "type": "upstream_error"}
                }
                try:
                    await _enqueue(f"data: {json.dumps(err_payload)}\n\n".encode("utf-8"))
                    await _enqueue(b"data: [DONE]\n\n")
                except Exception:
                    pass
            finally:
                ttft_s = f"{ttft:.1f}s" if ttft is not None else "none"
                log(
                    f"[{req_id}] Turn done (think={use_think}, tools={has_tools}) "
                    f"finish={finish_reason} ttft={ttft_s} content={saw_content} "
                    f"reasoning={saw_reasoning} tool_calls={saw_tool_calls} "
                    f"loop_breaker={loop_tripped} elapsed={time.time() - t0:.1f}s"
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
                            log(f"[{req_id}] Queue remained full on close; skipped sentinel.")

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
                    "serverInfo": {"name": "salad-qwen4-mcp", "version": "2.7.1"},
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
