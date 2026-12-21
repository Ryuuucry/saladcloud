#!/usr/bin/env python3
"""agy_salad_server.py — Google Antigravity Remote Control + Blender 5.2 + Fish Audio + Cartoon Shorts + Animation Skills + /files (v1.0.3).

Standalone SaladCloud container server for using Google Antigravity (`agy`) with your own
Google Antigravity account/tokens on a SaladCloud GPU (no local LLM / no 28 GB GGUF download):
- Leaves 100% of GPU VRAM (e.g. 24 GB RTX 3090) free for Blender 5.2 LTS EEVEE & video rendering
- Auto-installs Google Antigravity CLI (`agy`) in background
- Detects Native Linux GPU vs WSL2 host immediately on boot so you know if EEVEE uses hardware GPU
- Auto-installs shared video prereqs (git, ffmpeg, python3-venv, Node.js 22 LTS, Chromium/GL/EGL/libass libs)
- Auto-installs ALL THREE animation skill suites (individually toggleable via env vars):
  1) JosuaZxz/ricks-clip-skill + Blender 5.2 LTS (`INSTALL_RICKS_SKILL`, `BLENDER_VERSION`, `FISH_API_KEY`)
  2) Ryuuucry/saladcloud Cartoon_Shorts_Skill.zip (`INSTALL_CARTOON_SHORTS_SKILL`, `CARTOON_SHORTS_ZIP_URL`)
  3) artemnovitckii/claude-animation-skills (`INSTALL_ANIMATION_SKILLS`, optional `ANIMATION_SKILLS_VOICE`)
- Writes `/workspace/AGENTS.md` so Antigravity immediately knows skill paths, `FISH_API_KEY`, and `/files` delivery
- Mobile-friendly Safari Web Dashboard (`/agy?token=...`) with live diagnostics, PTY OAuth sign-in,
  and Remote Control management
- Token-protected `/files` & `/files/{path}` Safari MP4/MP3 Range-streaming and download browser
- Built-in Cloudflare Tunnel (`cloudflared`) with IPv6/IPv4 loopback auto-detection (no 502)
"""

import base64
import fcntl
import hmac
import html as html_lib
import io
import json
import mimetypes
import os
import platform
import pty
import re
import select
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tarfile
import termios
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse


# ==============================================================================
# Configuration (SaladCloud Environment Variables)
# ==============================================================================
def env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


HOST = os.getenv("HOST", "::")
PORT = int(os.getenv("PORT", "8080"))
UVICORN_KEEPALIVE_SEC = max(15, int(os.getenv("UVICORN_KEEPALIVE_SEC", "120")))

# Reuses your existing MCP_TOKEN or API_KEY automatically
ADMIN_TOKEN = (
    os.getenv("ADMIN_TOKEN", "").strip()
    or os.getenv("MCP_TOKEN", "").strip()
    or os.getenv("API_KEY", "").strip()
)
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "").strip().rstrip("/")

# Google Antigravity CLI & Remote Control settings
AGY_DEVICE_NAME = os.getenv("AGY_DEVICE_NAME", "salad-3090").strip() or "salad-3090"
AGY_INSTALL_URL = os.getenv("AGY_INSTALL_URL", "https://antigravity.google/cli/install.sh").strip()
AGY_AUTH_B64 = os.getenv("AGY_AUTH_B64", "").strip()
AGY_AUTO_START_REMOTE = env_bool("AGY_AUTO_START_REMOTE", True)

# Skill Suite 1: artemnovitckii/claude-animation-skills
INSTALL_ANIMATION_SKILLS = env_bool("INSTALL_ANIMATION_SKILLS", True)
ANIMATION_SKILLS_VOICE = env_bool("ANIMATION_SKILLS_VOICE", False)
ANIMATION_SKILLS_IPV4 = env_bool("ANIMATION_SKILLS_IPV4", True)
ANIMATION_SKILLS_REPO = os.getenv(
    "ANIMATION_SKILLS_REPO", "https://github.com/artemnovitckii/claude-animation-skills.git"
).strip()
ANIMATION_SKILLS_DIR = Path(
    os.getenv("ANIMATION_SKILLS_DIR", "/workspace/claude-animation-skills")
)

# Skill Suite 2: JosuaZxz/ricks-clip-skill + Blender 5.2 LTS
INSTALL_RICKS_SKILL = env_bool("INSTALL_RICKS_SKILL", True)
RICKS_REPO_URL = os.getenv(
    "RICKS_REPO_URL", "https://github.com/JosuaZxz/ricks-clip-skill.git"
).strip()
RICKS_DIR = Path(os.getenv("RICKS_DIR", "/workspace/ricks-clip-skill"))
BLENDER_VERSION = os.getenv("BLENDER_VERSION", "5.2.6").strip()
BLENDER_URL = os.getenv("BLENDER_URL", "").strip()

# Skill Suite 3: Cartoon_Shorts_Skill.zip (`rick-style-short` 2D-cards-in-3D Cycles Blender kit)
INSTALL_CARTOON_SHORTS_SKILL = env_bool("INSTALL_CARTOON_SHORTS_SKILL", True)
CARTOON_SHORTS_ZIP_URL = os.getenv(
    "CARTOON_SHORTS_ZIP_URL",
    "https://github.com/Ryuuucry/saladcloud/raw/main/Cartoon_Shorts_Skill.zip",
).strip()
CARTOON_KIT_DIR = Path(os.getenv("CARTOON_KIT_DIR", "/workspace/cartoon-kit"))

# Cloudflare Tunnel (optional fast HTTPS access for /agy and /files downloads)
ENABLE_CLOUDFLARED = env_bool("ENABLE_CLOUDFLARED", True)
CLOUDFLARE_TUNNEL_TOKEN = os.getenv("CLOUDFLARE_TUNNEL_TOKEN", "").strip()
CLOUDFLARED_PROTOCOL = os.getenv("CLOUDFLARED_PROTOCOL", "http2").strip().lower()
CLOUDFLARED_BIN_URL = os.getenv("CLOUDFLARED_BIN_URL", "").strip()
CLOUDFLARED_ORIGIN_URL = os.getenv("CLOUDFLARED_ORIGIN_URL", "").strip()

WORKSPACE_DIR = Path(os.getenv("WORKSPACE_DIR", "/workspace"))
CLOUDFLARED_LOG_PATH = Path("/tmp/cloudflared.log")
AGY_REMOTE_LOG_PATH = Path("/tmp/agy_remote.log")

SYS_INSTALL_LOCK = threading.Lock()
PTY_LOCK = threading.Lock()
TUNNEL_STOP_EVENT = threading.Event()

# Ensure ~/.local/bin is always in PATH for `agy`
HOME_DIR = Path(os.path.expanduser("~"))
LOCAL_BIN_DIR = HOME_DIR / ".local" / "bin"
if str(LOCAL_BIN_DIR) not in os.environ.get("PATH", "").split(":"):
    os.environ["PATH"] = f"{LOCAL_BIN_DIR}:{os.environ.get('PATH', '')}"

WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)

mimetypes.add_type("video/mp4", ".mp4")
mimetypes.add_type("video/webm", ".webm")
mimetypes.add_type("image/png", ".png")
mimetypes.add_type("image/jpeg", ".jpg")
mimetypes.add_type("image/webp", ".webp")
mimetypes.add_type("audio/mpeg", ".mp3")
mimetypes.add_type("audio/wav", ".wav")

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]")
URL_RE = re.compile(r"https://[^\s\"'<>)\]]+", re.IGNORECASE)
TRYCLOUDFLARE_URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com", re.IGNORECASE)

RUNTIME: Dict[str, Any] = {
    "service": "salad-antigravity",
    "version": "1.0.3",
    "phase": "initializing",
    "gpu_name": None,
    "vram_free_mib": 0,
    "vram_total_mib": 0,
    "ram_total_gib": 0.0,
    "disk_free_gb": 0.0,
    "is_wsl2": False,
    "render_gpu_mode": "checking",
    "agy_ready": False,
    "agy_phase": "pending",
    "agy_version": None,
    "agy_bin": None,
    "agy_error": None,
    "agy_logged_in": False,
    "remote_running": False,
    "remote_device_name": AGY_DEVICE_NAME,
    "remote_status_text": "Not started yet",
    "remote_mode": None,
    "remote_proc": None,
    "anim_skills_ready": False,
    "anim_skills_phase": "disabled" if not INSTALL_ANIMATION_SKILLS else "pending",
    "anim_skills_error": None,
    "anim_skills_voice": ANIMATION_SKILLS_VOICE,
    "ricks_ready": False,
    "ricks_phase": "disabled" if not INSTALL_RICKS_SKILL else "pending",
    "ricks_error": None,
    "cartoon_skill_ready": False,
    "cartoon_skill_phase": "disabled" if not INSTALL_CARTOON_SHORTS_SKILL else "pending",
    "cartoon_skill_error": None,
    "blender_version": None,
    "node_version": None,
    "ffmpeg_ready": False,
    "fish_api_key_set": bool(os.getenv("FISH_API_KEY", "").strip()),
    "detected_base_url": PUBLIC_BASE_URL,
    "tunnel_enabled": ENABLE_CLOUDFLARED,
    "tunnel_mode": ("named" if CLOUDFLARE_TUNNEL_TOKEN else "quick") if ENABLE_CLOUDFLARED else "disabled",
    "tunnel_ready": False,
    "tunnel_phase": "disabled" if not ENABLE_CLOUDFLARED else "pending",
    "tunnel_url": PUBLIC_BASE_URL if (ENABLE_CLOUDFLARED and CLOUDFLARE_TUNNEL_TOKEN and PUBLIC_BASE_URL) else None,
    "tunnel_error": None,
    "tunnel_proc": None,
}

PTY_STATE: Dict[str, Any] = {
    "active": False,
    "kind": None,  # "login" or "remote_tui"
    "proc": None,
    "master_fd": None,
    "buffer": "",
    "auth_url": None,
    "started_at": None,
    "exit_code": None,
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text).replace("\r\n", "\n").replace("\r", "\n")


def tail_file(path: Path, lines: int = 35) -> str:
    if not path.exists():
        return "(no log file)"
    try:
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(content[-lines:])
    except Exception as e:
        return f"(failed to read log: {e})"


def _cmd_first_line(cmd: List[str], timeout: int = 10) -> Optional[str]:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if res.returncode == 0:
            out = (res.stdout or res.stderr or "").strip().splitlines()
            return out[0].strip() if out else ""
    except Exception:
        pass
    return None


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


# ==============================================================================
# System / GPU / WSL2 Inspection
# ==============================================================================
def gpu_vram_info() -> Tuple[str, int, int, int]:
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
        rows = [[c.strip() for c in line.split(",")] for line in out.splitlines() if line.strip()]
        valid = [r for r in rows if len(r) >= 4]
        if not valid:
            return "unknown", 0, 0, 0
        return (
            valid[0][0],
            sum(int(r[1]) for r in valid),
            min(int(r[2]) for r in valid),
            sum(int(r[3]) for r in valid),
        )
    except Exception as e:
        return f"unknown ({e})", 0, 0, 0


def detect_host_gpu_environment() -> Tuple[bool, str]:
    is_wsl = False
    try:
        proc_ver = Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
        if "microsoft" in proc_ver or "wsl" in proc_ver:
            is_wsl = True
    except Exception:
        pass
    if Path("/dev/dxg").exists():
        is_wsl = True

    if is_wsl:
        return True, "WSL2 host (CUDA/Cycles fast; EEVEE may use CPU)"
    if RUNTIME.get("vram_total_mib", 0) > 0:
        return False, "Native Linux GPU (Fast EEVEE + CUDA)"
    return False, "No GPU detected"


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


def refresh_hw_stats() -> None:
    name, _used, free_mib, total_mib = gpu_vram_info()
    RUNTIME["gpu_name"] = name
    RUNTIME["vram_free_mib"] = free_mib
    RUNTIME["vram_total_mib"] = total_mib
    RUNTIME["ram_total_gib"] = round(system_ram_gib(), 1)
    RUNTIME["disk_free_gb"] = round(disk_free_gb(WORKSPACE_DIR), 1)
    is_wsl, mode_str = detect_host_gpu_environment()
    RUNTIME["is_wsl2"] = is_wsl
    RUNTIME["render_gpu_mode"] = mode_str


# ==============================================================================
# Google Antigravity CLI (`agy`) Installer, PTY OAuth Login & Remote Control
# ==============================================================================
def find_agy_bin() -> Optional[str]:
    for cand in [
        shutil.which("agy"),
        str(LOCAL_BIN_DIR / "agy"),
        "/usr/local/bin/agy",
        "/root/.local/bin/agy",
    ]:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def check_agy_login_status() -> bool:
    agy_bin = find_agy_bin()
    if not agy_bin:
        RUNTIME["agy_logged_in"] = False
        return False
    try:
        res = subprocess.run([agy_bin, "login", "--status"], capture_output=True, text=True, timeout=15)
        logged_in = res.returncode == 0
        RUNTIME["agy_logged_in"] = logged_in
        return logged_in
    except Exception:
        RUNTIME["agy_logged_in"] = False
        return False


def refresh_remote_status() -> Dict[str, Any]:
    agy_bin = find_agy_bin()
    if not agy_bin:
        RUNTIME["remote_running"] = False
        RUNTIME["remote_status_text"] = "agy CLI not installed yet"
        return {"running": False, "text": RUNTIME["remote_status_text"]}

    with PTY_LOCK:
        if PTY_STATE["active"] and PTY_STATE["kind"] == "remote_tui":
            RUNTIME["remote_running"] = True
            RUNTIME["remote_mode"] = "interactive-pty"
            RUNTIME["remote_status_text"] = "Interactive agy --remote-control PTY session active"
            return {"running": True, "text": RUNTIME["remote_status_text"]}

    try:
        res = subprocess.run(
            [agy_bin, "remote-control", "status"],
            cwd=str(WORKSPACE_DIR),
            capture_output=True,
            text=True,
            timeout=15,
        )
        out = strip_ansi(((res.stdout or "") + "\n" + (res.stderr or "")).strip())
        low = out.lower()
        running = (
            res.returncode == 0
            and ("not running" not in low)
            and ("stopped" not in low)
            and ("inactive" not in low)
            and bool(out)
        )
        RUNTIME["remote_running"] = running
        RUNTIME["remote_status_text"] = out or (f"exit_code={res.returncode}")
        if running:
            RUNTIME["remote_mode"] = "daemon"
        return {"running": running, "text": RUNTIME["remote_status_text"]}
    except Exception as e:
        RUNTIME["remote_status_text"] = f"status check error: {e}"
        return {"running": RUNTIME["remote_running"], "text": RUNTIME["remote_status_text"]}


def start_agy_remote_control(device_name: Optional[str] = None) -> Tuple[bool, str]:
    agy_bin = find_agy_bin()
    if not agy_bin:
        return False, "agy CLI is still installing. Wait a moment and retry."
    if not check_agy_login_status():
        return False, "Not signed in to Google Antigravity yet. Complete Sign-In first."

    name = (device_name or RUNTIME.get("remote_device_name") or AGY_DEVICE_NAME).strip()
    name = re.sub(r"[^a-zA-Z0-9._-]+", "-", name).strip("-") or "salad-3090"
    RUNTIME["remote_device_name"] = name

    log(f"agy: starting Remote Control daemon (name={name})...")
    try:
        res = subprocess.run(
            [agy_bin, "remote-control", "start", "--name", name],
            cwd=str(WORKSPACE_DIR),
            capture_output=True,
            text=True,
            timeout=45,
        )
        out = strip_ansi(((res.stdout or "") + "\n" + (res.stderr or "")).strip())
        with open(AGY_REMOTE_LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(f"\n[{time.strftime('%H:%M:%S')}] agy remote-control start --name {name}\n{out}\n")
        st = refresh_remote_status()
        if res.returncode == 0 or st["running"]:
            RUNTIME["remote_running"] = True
            RUNTIME["remote_mode"] = "daemon"
            log(f"agy: Remote Control started (name={name})")
            return True, out or f"Remote Control started as '{name}'."
        return False, out or f"agy remote-control start exited {res.returncode}"
    except Exception as e:
        return False, f"Failed to start Remote Control: {e}"


def stop_agy_remote_control() -> Tuple[bool, str]:
    with PTY_LOCK:
        if PTY_STATE["active"] and PTY_STATE["kind"] == "remote_tui":
            _close_pty_locked()

    agy_bin = find_agy_bin()
    if not agy_bin:
        return False, "agy CLI not installed."
    try:
        res = subprocess.run(
            [agy_bin, "remote-control", "stop"],
            cwd=str(WORKSPACE_DIR),
            capture_output=True,
            text=True,
            timeout=20,
        )
        out = strip_ansi(((res.stdout or "") + "\n" + (res.stderr or "")).strip())
        RUNTIME["remote_running"] = False
        RUNTIME["remote_status_text"] = out or "Stopped"
        return True, out or "Remote Control stopped."
    except Exception as e:
        return False, f"Error stopping Remote Control: {e}"


def _close_pty_locked() -> None:
    proc = PTY_STATE.get("proc")
    if proc and proc.poll() is None:
        _kill_proc_group(proc)
    fd = PTY_STATE.get("master_fd")
    if fd is not None:
        try:
            os.close(fd)
        except OSError:
            pass
    PTY_STATE["active"] = False
    PTY_STATE["proc"] = None
    PTY_STATE["master_fd"] = None


def _extract_auth_url(clean_text: str) -> Optional[str]:
    urls = URL_RE.findall(clean_text)
    for u in urls:
        low = u.lower()
        if "accounts.google.com" in low or "oauth" in low or "antigravity.google" in low:
            return u.rstrip(".,;:")
    return urls[0].rstrip(".,;:") if urls else None


def _pty_reader_worker(proc: subprocess.Popen, master_fd: int, kind: str) -> None:
    try:
        while True:
            r, _, _ = select.select([master_fd], [], [], 0.5)
            if master_fd in r:
                try:
                    chunk = os.read(master_fd, 4096)
                except OSError:
                    break
                if not chunk:
                    break
                clean = strip_ansi(chunk.decode("utf-8", errors="replace"))
                with PTY_LOCK:
                    PTY_STATE["buffer"] = (PTY_STATE["buffer"] + clean)[-20000:]
                    if kind == "login" and not PTY_STATE["auth_url"]:
                        found = _extract_auth_url(PTY_STATE["buffer"])
                        if found:
                            PTY_STATE["auth_url"] = found
                            log(f"agy login URL captured: {found[:80]}...")
            elif proc.poll() is not None:
                break
    finally:
        rc = proc.poll()
        if rc is None:
            try:
                rc = proc.wait(timeout=2)
            except Exception:
                rc = -1
        with PTY_LOCK:
            if PTY_STATE.get("master_fd") == master_fd:
                try:
                    os.close(master_fd)
                except OSError:
                    pass
                PTY_STATE["master_fd"] = None
                PTY_STATE["proc"] = None
                PTY_STATE["active"] = False
                PTY_STATE["exit_code"] = rc

        log(f"PTY session ({kind}) exited with code {rc}")
        if kind == "login":
            logged_in = check_agy_login_status()
            if logged_in and AGY_AUTO_START_REMOTE:
                start_agy_remote_control(RUNTIME.get("remote_device_name"))


def start_pty_session(cmd: List[str], kind: str) -> Tuple[bool, str]:
    with PTY_LOCK:
        _close_pty_locked()
        master_fd, slave_fd = pty.openpty()
        try:
            winsize = struct.pack("HHHH", 40, 240, 0, 0)
            fcntl.ioctl(slave_fd, termios.TIOCSWINSZ, winsize)
        except Exception:
            pass

        env = dict(os.environ)
        env["TERM"] = "xterm-256color"
        env["COLUMNS"] = "240"
        env["LINES"] = "40"
        env["NO_COLOR"] = "1"
        env["BROWSER"] = "false"

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(WORKSPACE_DIR),
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                env=env,
                start_new_session=True,
                close_fds=True,
            )
        except Exception as e:
            os.close(master_fd)
            os.close(slave_fd)
            return False, f"Failed to spawn PTY command: {e}"
        finally:
            try:
                os.close(slave_fd)
            except OSError:
                pass

        PTY_STATE["active"] = True
        PTY_STATE["kind"] = kind
        PTY_STATE["proc"] = proc
        PTY_STATE["master_fd"] = master_fd
        PTY_STATE["buffer"] = f"$ {' '.join(cmd)}\n"
        PTY_STATE["auth_url"] = None
        PTY_STATE["started_at"] = time.time()
        PTY_STATE["exit_code"] = None

    threading.Thread(
        target=_pty_reader_worker, args=(proc, master_fd, kind), daemon=True
    ).start()
    return True, f"Started {kind} session."


def send_pty_input(text: str, append_newline: bool = True) -> Tuple[bool, str]:
    with PTY_LOCK:
        fd = PTY_STATE.get("master_fd")
        if not PTY_STATE.get("active") or fd is None:
            return False, "No active terminal session. Tap Start Google Sign-In first."
        payload = (text + ("\n" if append_newline else "")).encode("utf-8")
        try:
            os.write(fd, payload)
        except OSError as e:
            return False, f"Failed writing to PTY: {e}"
    return True, "Sent input to terminal."


def restore_agy_auth_b64() -> bool:
    if not AGY_AUTH_B64:
        return False
    try:
        raw = base64.b64decode(AGY_AUTH_B64.encode("ascii"))
        buf = io.BytesIO(raw)
        with tarfile.open(fileobj=buf, mode="r:gz") as tf:
            for member in tf.getmembers():
                clean = member.name.lstrip("./")
                if not (clean.startswith(".gemini") or clean.startswith(".config/antigravity")):
                    raise RuntimeError(f"Blocked unsafe tar path: {member.name}")
                if ".." in Path(clean).parts:
                    raise RuntimeError(f"Blocked path traversal in AGY_AUTH_B64: {member.name}")
            tf.extractall(path=str(HOME_DIR))
        log("agy: restored credentials from AGY_AUTH_B64.")
        return True
    except Exception as e:
        log(f"agy: failed to restore AGY_AUTH_B64: {e}")
        return False


def export_agy_auth_b64() -> Tuple[bool, str]:
    gemini_dir = HOME_DIR / ".gemini"
    if not gemini_dir.exists():
        return False, "No ~/.gemini directory found yet. Sign in first."
    buf = io.BytesIO()
    skip_dirs = {"log", "logs", "brain", "cache", "tmp"}
    added = 0
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for cur_root, dirnames, filenames in os.walk(gemini_dir):
            dirnames[:] = [d for d in dirnames if d.lower() not in skip_dirs]
            for fn in filenames:
                p = Path(cur_root) / fn
                try:
                    if p.stat().st_size > 2_000_000:
                        continue
                    rel = p.relative_to(HOME_DIR).as_posix()
                    tf.add(str(p), arcname=rel)
                    added += 1
                except Exception:
                    continue
    if added == 0:
        return False, "No credential files found inside ~/.gemini."
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return True, b64


def write_workspace_agents_md() -> None:
    agents_md = WORKSPACE_DIR / "AGENTS.md"
    marker = "<!-- salad-antigravity-managed -->"
    if agents_md.exists():
        try:
            existing = agents_md.read_text(encoding="utf-8", errors="ignore")
            if marker not in existing:
                return
        except Exception:
            return

    gpu_note = (
        "WARNING: This node is running under WSL2 (`/dev/dxg`). Headless Blender EEVEE may fall back to CPU (`llvmpipe`); "
        "verify quickly or use Cycles CUDA/OptiX if EEVEE is slow."
        if RUNTIME.get("is_wsl2")
        else "Native Linux NVIDIA GPU node — headless Blender 5.2 GPU EEVEE and CUDA are directly available."
    )
    content = (
        f"{marker}\n"
        "# SaladCloud GPU Video Rendering Workspace\n\n"
        "You are running directly on a SaladCloud Linux GPU container with full access to `/workspace`.\n\n"
        f"## Hardware Note\n- {gpu_note}\n\n"
        "## Installed Tools & Skills\n"
        "- **Blender 5.2 LTS** (`/usr/local/bin/blender`, headless GPU EEVEE enabled)\n"
        "- **Node.js 22 LTS** + **FFmpeg** + **faster-whisper** + **NumPy/SciPy/Pillow**\n"
        "- **Fish Audio API:** `FISH_API_KEY` environment variable is available when configured\n"
        f"- **Ricks Clip Skill:** `{RICKS_DIR}/skills/ricks-clips-animation/SKILL.md` "
        f"and `{RICKS_DIR}/skills/brain-snack-animation/SKILL.md`\n"
        f"- **Cartoon Shorts Skill (rick-style-short):** `{CARTOON_KIT_DIR}/rick-style-short/SKILL.md` "
        f"(kit root: `{CARTOON_KIT_DIR}`, Linux-adapted with `/usr/local/bin/blender`, Cycles GPU, `cv2`, and cross-platform `watchdog.py`)\n"
        f"- **Claude Animation Skills:** `{ANIMATION_SKILLS_DIR}/skills/*/SKILL.md`\n\n"
        "## Output & Download Rules\n"
        "- Save all finished `.mp4` videos, `.mp3` previews, and `.png` contact sheets inside `/workspace/<project-name>/`.\n"
        "- Any file saved under `/workspace` is immediately streamable and downloadable on the user's iPhone via `/files`.\n"
    )
    try:
        agents_md.write_text(content, encoding="utf-8")
    except Exception as e:
        log(f"Could not write AGENTS.md: {e}")


# ==============================================================================
# Shared Background Installers: Antigravity CLI + Blender 5.2 + Both Skill Suites
# ==============================================================================
def _pip_install(packages: List[str], timeout: int = 360) -> None:
    cmd = [sys.executable, "-m", "pip", "install", "--break-system-packages", "-q"] + packages
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        cmd = [sys.executable, "-m", "pip", "install", "-q"] + packages
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip()[:500] or f"pip exit {res.returncode}")


def _build_blender_candidate_urls(version: str, custom_url: str = "") -> List[Tuple[str, str]]:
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
                headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) salad-antigravity/1.0.3"},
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
            ) or sorted(Path("/opt").glob("blender-*"), key=lambda p: p.stat().st_mtime, reverse=True)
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


def _install_agy_cli() -> None:
    try:
        RUNTIME["agy_phase"] = "installing"
        RUNTIME["agy_error"] = None
        existing = find_agy_bin()
        if not existing:
            log(f"agy: installing Google Antigravity CLI from {AGY_INSTALL_URL} ...")
            res = subprocess.run(
                ["bash", "-lc", f"set -e; curl -fsSL {AGY_INSTALL_URL} | bash"],
                capture_output=True,
                text=True,
                timeout=240,
            )
            if res.returncode != 0:
                raise RuntimeError(
                    (res.stderr or res.stdout or f"installer exit {res.returncode}")[-600:]
                )
            existing = find_agy_bin()
            if not existing:
                raise RuntimeError("agy binary not found after install script completed.")

        usr_link = Path("/usr/local/bin/agy")
        if str(usr_link) != existing and not usr_link.exists():
            try:
                usr_link.symlink_to(existing)
            except Exception:
                pass

        RUNTIME["agy_bin"] = existing
        RUNTIME["agy_version"] = _cmd_first_line([existing, "--version"]) or "installed"
        RUNTIME["agy_ready"] = True
        RUNTIME["agy_phase"] = "ready"
        log(f"agy READY | version={RUNTIME['agy_version']} | bin={existing}")

        if AGY_AUTH_B64:
            restore_agy_auth_b64()

        if check_agy_login_status():
            log("agy: already authenticated.")
            if AGY_AUTO_START_REMOTE:
                start_agy_remote_control(AGY_DEVICE_NAME)
        else:
            RUNTIME["remote_status_text"] = "Sign in at /agy to connect Remote Control"
    except Exception as e:
        RUNTIME["agy_ready"] = False
        RUNTIME["agy_phase"] = "failed"
        RUNTIME["agy_error"] = str(e)
        log(f"agy install failed: {e}")


def _ensure_shared_video_prereqs() -> None:
    log("Installing shared prerequisites (git, ffmpeg, python3-venv, Node 22 LTS, Chromium/GL/EGL libs)...")
    with SYS_INSTALL_LOCK:
        subprocess.run(
            [
                "bash",
                "-c",
                "set -e; apt-get update -qq; "
                "apt-get install -y -qq "
                "git ffmpeg xz-utils gnupg xvfb python3-venv fonts-dejavu-core fonts-liberation "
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
                if int(node_ver[1:].split(".", 1)[0]) >= 18:
                    need_node = False
            except ValueError:
                pass
        if need_node:
            log("Installing Node.js 22 LTS...")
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
        log(f"Shared prereqs ready (node={node_ver}, ffmpeg={RUNTIME['ffmpeg_ready']})")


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
            subprocess.run(
                ["git", "clone", "--depth", "1", ANIMATION_SKILLS_REPO, str(ANIMATION_SKILLS_DIR)],
                check=True,
                timeout=120,
            )
        RUNTIME["anim_skills_phase"] = (
            "running_install_voice" if ANIMATION_SKILLS_VOICE else "running_install"
        )
        install_cmd = ["./install.sh", "--voice"] if ANIMATION_SKILLS_VOICE else ["./install.sh"]
        env = dict(os.environ)
        if ANIMATION_SKILLS_IPV4:
            env["ANIM_IPV4"] = "1"
        anim_log = Path("/tmp/anim_install.log")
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
            raise RuntimeError(f"install.sh exited {res.returncode}:\n{tail_file(anim_log, 20)}")
        RUNTIME["anim_skills_ready"] = True
        RUNTIME["anim_skills_phase"] = "ready"
        log(f"claude-animation-skills READY | voice={ANIMATION_SKILLS_VOICE}")
    except Exception as e:
        RUNTIME["anim_skills_ready"] = False
        RUNTIME["anim_skills_phase"] = "failed"
        RUNTIME["anim_skills_error"] = str(e)
        log(f"claude-animation-skills failed: {e}")


def _install_ricks_clip_skill() -> None:
    if not INSTALL_RICKS_SKILL:
        RUNTIME["ricks_phase"] = "disabled"
        return
    try:
        RUNTIME["ricks_error"] = None
        RUNTIME["ricks_phase"] = "installing_blender"
        RUNTIME["blender_version"] = _install_blender_52()

        RUNTIME["ricks_phase"] = "installing_python_deps"
        with SYS_INSTALL_LOCK:
            _pip_install(["numpy", "scipy", "faster-whisper", "requests", "pillow"], timeout=420)

        RUNTIME["ricks_phase"] = "cloning_repo"
        if not (RICKS_DIR / "skills").is_dir():
            if RICKS_DIR.exists():
                shutil.rmtree(RICKS_DIR, ignore_errors=True)
            RICKS_DIR.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "clone", "--depth", "1", RICKS_REPO_URL, str(RICKS_DIR)],
                check=True,
                timeout=120,
            )
        RUNTIME["fish_api_key_set"] = bool(os.getenv("FISH_API_KEY", "").strip())
        RUNTIME["ricks_ready"] = True
        RUNTIME["ricks_phase"] = "ready"
        log(f"ricks-clip-skill READY | blender={RUNTIME['blender_version']}")
    except Exception as e:
        RUNTIME["ricks_ready"] = False
        RUNTIME["ricks_phase"] = "failed"
        RUNTIME["ricks_error"] = str(e)
        log(f"ricks-clip-skill failed: {e}")

def _normalize_github_download_url(url: str) -> str:
    m = re.match(r"^https?://github\.com/([^/]+/[^/]+)/blob/(.+)$", url.strip())
    if m:
        return f"https://github.com/{m.group(1)}/raw/{m.group(2)}"
    return url.strip()


def _patch_cartoon_kit_for_linux(kit_root: Path) -> Tuple[int, bool]:
    """Point C:\cartoon-kit paths to kit_root, normalize Windows backslashes, and make watchdog.py Linux-safe."""
    root_posix = kit_root.resolve().as_posix()
    updated = 0
    win_root_re = re.compile(r"""C:[\\/]+cartoon-kit([^"'\r\n]*)""")

    for py_file in kit_root.rglob("*.py"):
        if py_file.name == "set_root.py":
            continue
        try:
            raw = py_file.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue

        def _repl(match: re.Match) -> str:
            rest = match.group(1).replace("\\", "/")
            return root_posix + rest

        new_txt = win_root_re.sub(_repl, raw)
        if new_txt != raw:
            py_file.write_text(new_txt, encoding="utf-8")
            updated += 1

    watchdog_patched = False
    wd_path = kit_root / "rick-match" / "render" / "watchdog.py"
    if wd_path.is_file():
        linux_watchdog = """# Render watchdog (Linux + Windows cross-platform).
# python render/watchdog.py --watch OUTDIR [--stall 600] [--max 3600] [--log FILE] -- <command ...>
import argparse, os, signal, subprocess, sys, time


def blender_pids():
    if os.name == "nt":
        out = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq blender.exe", "/FO", "CSV", "/NH"],
            capture_output=True, text=True,
        ).stdout
        return [int(l.split('","')[1]) for l in out.splitlines() if l.startswith('"blender.exe"')]
    res = subprocess.run(["pgrep", "-x", "blender"], capture_output=True, text=True)
    return [int(x) for x in res.stdout.split() if x.isdigit()]


def kill_tree(pid):
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True)
        return
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
        time.sleep(1.5)
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except Exception:
        try:
            os.kill(pid, signal.SIGKILL)
        except Exception:
            pass


def newest(d):
    t, n = 0.0, 0
    for r, _, fs in os.walk(d):
        for f in fs:
            try:
                t = max(t, os.path.getmtime(os.path.join(r, f)))
                n += 1
            except OSError:
                pass
    return t, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", required=True)
    ap.add_argument("--stall", type=float, default=600)
    ap.add_argument("--max", type=float, default=3600)
    ap.add_argument("--log")
    ap.add_argument("--kill-stale", action="store_true")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd

    def say(m):
        line = time.strftime("%H:%M:%S ") + "WATCHDOG " + m
        print(line, flush=True)
        if a.log:
            with open(a.log, "a", encoding="utf-8") as fh:
                fh.write(line + "\\n")

    stale = blender_pids()
    if stale:
        if not a.kill_stale:
            say(f"blender already running {stale}: refusing (pass --kill-stale)")
            sys.exit(3)
        for p in stale:
            kill_tree(p)
        say(f"killed stale blender {stale}")
        time.sleep(2)

    os.makedirs(a.watch, exist_ok=True)
    t0 = time.time()
    last_t, last_n = newest(a.watch)
    last_change = t0
    say(f"start (stall {a.stall:.0f}s, max {a.max:.0f}s): {' '.join(cmd)}")
    pr = subprocess.Popen(cmd, start_new_session=(os.name != "nt"))
    while True:
        try:
            rc = pr.wait(timeout=15)
            say(f"done rc={rc} in {time.time() - t0:.0f}s")
            sys.exit(rc)
        except subprocess.TimeoutExpired:
            pass
        t, n = newest(a.watch)
        now = time.time()
        if t > last_t or n != last_n:
            last_t, last_n, last_change = t, n, now
        why = None
        if now - last_change > a.stall:
            why = f"stall: nothing new in {a.watch} for {now - last_change:.0f}s"
        elif now - t0 > a.max:
            why = f"timeout: run passed {a.max:.0f}s"
        if why:
            say(why + " -> killing the process tree")
            kill_tree(pr.pid)
            for p in blender_pids():
                kill_tree(p)
            sys.exit(124)


if __name__ == "__main__":
    main()
"""
        wd_path.write_text(linux_watchdog, encoding="utf-8")
        watchdog_patched = True

    return updated, watchdog_patched


def _link_cartoon_shorts_skill(skill_dir: Path) -> None:
    if not (skill_dir / "SKILL.md").is_file():
        return
    targets = [
        WORKSPACE_DIR / ".agents" / "skills" / "rick-style-short",
        WORKSPACE_DIR / ".claude" / "skills" / "rick-style-short",
        HOME_DIR / ".gemini" / "antigravity" / "skills" / "rick-style-short",
    ]
    for dst in targets:
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.is_symlink():
                dst.unlink()
            elif dst.exists():
                continue
            dst.symlink_to(skill_dir)
        except Exception as e:
            log(f"CartoonShorts: could not link skill to {dst}: {e}")


def _install_cartoon_shorts_skill() -> None:
    if not INSTALL_CARTOON_SHORTS_SKILL:
        RUNTIME["cartoon_skill_phase"] = "disabled"
        return
    zip_path = Path("/tmp/Cartoon_Shorts_Skill.zip")
    try:
        RUNTIME["cartoon_skill_error"] = None
        if not _cmd_first_line(["blender", "--version"]):
            RUNTIME["cartoon_skill_phase"] = "installing_blender"
            RUNTIME["blender_version"] = _install_blender_52()

        RUNTIME["cartoon_skill_phase"] = "installing_python_deps"
        with SYS_INSTALL_LOCK:
            _pip_install(
                ["numpy", "scipy", "faster-whisper", "requests", "pillow", "opencv-python-headless"],
                timeout=420,
            )

        skill_dir = CARTOON_KIT_DIR / "rick-style-short"
        if not (skill_dir / "SKILL.md").is_file() or not (CARTOON_KIT_DIR / "rick-match").is_dir():
            url = _normalize_github_download_url(CARTOON_SHORTS_ZIP_URL)
            RUNTIME["cartoon_skill_phase"] = "downloading_zip"
            log(f"CartoonShorts: downloading {url} ...")
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) salad-antigravity/1.0.3"},
            )
            with urllib.request.urlopen(req, timeout=180) as resp, open(zip_path, "wb") as out:
                if getattr(resp, "status", 200) != 200:
                    raise RuntimeError(f"HTTP {resp.status}")
                shutil.copyfileobj(resp, out, length=2 * 1024 * 1024)

            if not zipfile.is_zipfile(zip_path):
                raise RuntimeError("Downloaded file is not a valid ZIP archive (check GitHub raw link)")

            RUNTIME["cartoon_skill_phase"] = "extracting_zip"
            CARTOON_KIT_DIR.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                for member in zf.infolist():
                    dest = (CARTOON_KIT_DIR / member.filename).resolve()
                    if not str(dest).startswith(str(CARTOON_KIT_DIR.resolve())):
                        raise RuntimeError(f"Blocked unsafe zip path: {member.filename}")
                zf.extractall(CARTOON_KIT_DIR)
            zip_path.unlink(missing_ok=True)

            inner_kit = skill_dir / "kit"
            if inner_kit.is_dir():
                for child in inner_kit.iterdir():
                    target = CARTOON_KIT_DIR / child.name
                    if target.exists():
                        if target.is_dir():
                            shutil.rmtree(target)
                        else:
                            target.unlink()
                    if child.is_dir():
                        shutil.copytree(child, target)
                    else:
                        shutil.copy2(child, target)

        RUNTIME["cartoon_skill_phase"] = "patching_linux_paths"
        updated_files, wd_ok = _patch_cartoon_kit_for_linux(CARTOON_KIT_DIR)
        _link_cartoon_shorts_skill(skill_dir)

        RUNTIME["cartoon_skill_ready"] = True
        RUNTIME["cartoon_skill_phase"] = "ready"
        log(
            f"CartoonShorts READY | dir={CARTOON_KIT_DIR} | linux_paths_patched={updated_files} | watchdog_linux={wd_ok}"
        )
    except Exception as e:
        zip_path.unlink(missing_ok=True)
        RUNTIME["cartoon_skill_ready"] = False
        RUNTIME["cartoon_skill_phase"] = "failed"
        RUNTIME["cartoon_skill_error"] = str(e)
        log(f"CartoonShorts install failed: {e}")



def bootstrap_worker() -> None:
    refresh_hw_stats()
    log(
        f"Hardware: {RUNTIME['gpu_name']} (VRAM {RUNTIME['vram_free_mib']}/{RUNTIME['vram_total_mib']} MiB free) | "
        f"RAM={RUNTIME['ram_total_gib']} GiB | DiskFree={RUNTIME['disk_free_gb']} GB | "
        f"Host={RUNTIME['render_gpu_mode']}"
    )
    write_workspace_agents_md()

    # 1. Install Google Antigravity CLI immediately so you can sign in within ~30s of boot
    RUNTIME["phase"] = "installing_agy"
    _install_agy_cli()

    # 2. Install shared video prereqs + all enabled skill suites in background
    if INSTALL_ANIMATION_SKILLS or INSTALL_RICKS_SKILL or INSTALL_CARTOON_SHORTS_SKILL:
        RUNTIME["phase"] = "installing_skills"
        try:
            if INSTALL_ANIMATION_SKILLS:
                RUNTIME["anim_skills_phase"] = "installing_system_deps"
            if INSTALL_RICKS_SKILL:
                RUNTIME["ricks_phase"] = "installing_system_deps"
            if INSTALL_CARTOON_SHORTS_SKILL:
                RUNTIME["cartoon_skill_phase"] = "installing_system_deps"
            _ensure_shared_video_prereqs()
            _install_ricks_clip_skill()
            _install_cartoon_shorts_skill()
            _install_claude_animation_skills()
        except Exception as e:
            log(f"Skill suite install error: {e}")
            if INSTALL_ANIMATION_SKILLS and not RUNTIME["anim_skills_ready"]:
                RUNTIME["anim_skills_phase"] = "failed"
                RUNTIME["anim_skills_error"] = str(e)
            if INSTALL_RICKS_SKILL and not RUNTIME["ricks_ready"]:
                RUNTIME["ricks_phase"] = "failed"
                RUNTIME["ricks_error"] = str(e)
            if INSTALL_CARTOON_SHORTS_SKILL and not RUNTIME["cartoon_skill_ready"]:
                RUNTIME["cartoon_skill_phase"] = "failed"
                RUNTIME["cartoon_skill_error"] = str(e)

    RUNTIME["phase"] = "ready"
    log("ALL BOOTSTRAP TASKS COMPLETE.")


# ==============================================================================
# Cloudflare Tunnel (cloudflared) with IPv6/IPv4 Auto-Origin Probing
# ==============================================================================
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
    req = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) salad-antigravity/1.0.3"}
    )
    with urllib.request.urlopen(req, timeout=90) as resp, open(part, "wb") as out:
        shutil.copyfileobj(resp, out, length=2 * 1024 * 1024)
    if part.stat().st_size < 5_000_000:
        part.unlink(missing_ok=True)
        raise RuntimeError("Downloaded cloudflared binary too small")
    os.chmod(part, 0o755)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(part), str(target))
    return str(target)


def _resolve_cloudflared_origin() -> str:
    if CLOUDFLARED_ORIGIN_URL:
        return CLOUDFLARED_ORIGIN_URL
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


def stop_cloudflared() -> None:
    TUNNEL_STOP_EVENT.set()
    proc = RUNTIME.get("tunnel_proc")
    if proc and proc.poll() is None:
        _kill_proc_group(proc)
    RUNTIME["tunnel_proc"] = None
    RUNTIME["tunnel_ready"] = False


def run_cloudflared_supervisor() -> None:
    if not ENABLE_CLOUDFLARED:
        return
    if TUNNEL_STOP_EVENT.wait(1.5):
        return
    backoff = 5.0
    while not TUNNEL_STOP_EVENT.is_set():
        proc: Optional[subprocess.Popen] = None
        try:
            cf_bin = _ensure_cloudflared_bin()
            origin_url = _resolve_cloudflared_origin()
            cmd = [cf_bin, "tunnel", "--no-autoupdate"]
            if CLOUDFLARED_PROTOCOL in ("http2", "quic", "auto"):
                cmd.extend(["--protocol", CLOUDFLARED_PROTOCOL])
            mode = "named" if CLOUDFLARE_TUNNEL_TOKEN else "quick"
            if mode == "named":
                cmd.extend(["run", "--token", CLOUDFLARE_TUNNEL_TOKEN])
            else:
                cmd.extend(["--url", origin_url])
                RUNTIME["tunnel_url"] = None

            RUNTIME["tunnel_mode"] = mode
            RUNTIME["tunnel_phase"] = "connecting"
            RUNTIME["tunnel_error"] = None
            log(f"cloudflared: starting {mode} tunnel (origin={origin_url})...")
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

            with open(CLOUDFLARED_LOG_PATH, "a", encoding="utf-8", buffering=1) as log_fh:
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line = raw_line.rstrip("\r\n")
                    if not line:
                        continue
                    log_fh.write(line + "\n")
                    low = line.lower()
                    if mode == "quick" and not RUNTIME["tunnel_url"]:
                        m = TRYCLOUDFLARE_URL_RE.search(line)
                        if m:
                            t_url = m.group(0).rstrip("/")
                            RUNTIME["tunnel_url"] = t_url
                            RUNTIME["tunnel_ready"] = True
                            RUNTIME["tunnel_phase"] = "ready"
                            backoff = 5.0
                            log(
                                "\n================================================================\n"
                                f"ANTIGRAVITY DASHBOARD : {t_url}/agy?token=<ADMIN_TOKEN>\n"
                                f"SAFARI VIDEO INBOX    : {t_url}/files?html=1&ext=.mp4,.png&token=<ADMIN_TOKEN>\n"
                                f"HEALTH CHECK          : {t_url}/health\n"
                                "================================================================"
                            )
                    elif mode == "named" and not RUNTIME["tunnel_ready"]:
                        if "registered tunnel connection" in low:
                            RUNTIME["tunnel_ready"] = True
                            RUNTIME["tunnel_phase"] = "ready"
                            backoff = 5.0
                            if PUBLIC_BASE_URL:
                                RUNTIME["tunnel_url"] = PUBLIC_BASE_URL
                            log("cloudflared: named tunnel CONNECTED")

            rc = proc.wait(timeout=5)
            RUNTIME["tunnel_proc"] = None
            RUNTIME["tunnel_ready"] = False
            if TUNNEL_STOP_EVENT.is_set():
                break
            RUNTIME["tunnel_phase"] = "restarting"
            RUNTIME["tunnel_error"] = f"cloudflared exited with code {rc}"
        except Exception as e:
            RUNTIME["tunnel_ready"] = False
            RUNTIME["tunnel_phase"] = "restarting"
            RUNTIME["tunnel_error"] = str(e)
            if proc and proc.poll() is None:
                _kill_proc_group(proc)
            RUNTIME["tunnel_proc"] = None
        if TUNNEL_STOP_EVENT.wait(backoff):
            break
        backoff = min(backoff * 1.5, 30.0)


# ==============================================================================
# Workspace File Helpers & Auth
# ==============================================================================
def _resolve_workspace_safe(raw_path: str) -> Tuple[Path, str]:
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


def _build_file_url(rel_posix: str, download: bool = False) -> str:
    quoted = urllib.parse.quote(rel_posix.lstrip("/"), safe="/")
    params: List[str] = []
    if download:
        params.append("download=1")
    if ADMIN_TOKEN:
        params.append("token=" + urllib.parse.quote(ADMIN_TOKEN, safe=""))
    qs = ("?" + "&".join(params)) if params else ""
    base = (PUBLIC_BASE_URL or RUNTIME.get("detected_base_url") or RUNTIME.get("tunnel_url") or "").rstrip("/")
    return f"{base}/files/{quoted}{qs}"


def verify_admin_auth(authorization: Optional[str], query_token: Optional[str]) -> None:
    if not ADMIN_TOKEN:
        return
    if query_token and hmac.compare_digest(query_token.strip(), ADMIN_TOKEN):
        return
    if authorization and authorization.lower().startswith("bearer "):
        if hmac.compare_digest(authorization[7:].strip(), ADMIN_TOKEN):
            return
    raise HTTPException(
        status_code=401,
        detail="Unauthorized — append ?token=YOUR_MCP_TOKEN (or Authorization: Bearer header)",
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


def _collect_workspace_files(subdir: str = "", ext_filter: str = "", recursive: bool = True, limit: int = 200) -> List[Dict[str, Any]]:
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
    skip_dirs = {"node_modules", ".git", "__pycache__", ".cache", ".venv"}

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
                        "preview_url": _build_file_url(rel, download=False),
                        "download_url": _build_file_url(rel, download=True),
                    }
                )
    else:
        for p in sorted(base_dir.iterdir(), key=lambda x: x.name):
            if not p.is_file() or (exts and p.suffix.lower() not in exts):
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
                    "preview_url": _build_file_url(rel, download=False),
                    "download_url": _build_file_url(rel, download=True),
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


# ==============================================================================
# Mobile-Friendly Safari Dashboard (/agy)
# ==============================================================================
def _render_agy_dashboard(token_val: str) -> str:
    tok_js = json.dumps(token_val or "")
    dev_esc = html_lib.escape(RUNTIME["remote_device_name"], quote=True)
    return f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SaladCloud Antigravity Control</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ background:#0d1117; color:#e6edf3; font-family:-apple-system,BlinkMacSystemFont,sans-serif; margin:0; padding:14px; }}
  h1 {{ font-size:20px; margin:0 0 12px; }}
  h2 {{ font-size:15px; margin:0 0 8px; color:#c9d1d9; }}
  .card {{ background:#161b22; border:1px solid #30363d; border-radius:12px; padding:14px; margin-bottom:12px; }}
  .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:8px; }}
  .badge {{ background:#0d1117; border:1px solid #30363d; border-radius:8px; padding:8px 10px; font-size:12px; }}
  .ok {{ color:#3fb950; font-weight:700; }}
  .warn {{ color:#d29922; font-weight:700; }}
  .err {{ color:#f85149; font-weight:700; }}
  .row {{ display:flex; gap:8px; flex-wrap:wrap; margin-top:8px; }}
  button, a.btn {{
    display:inline-block; background:#238636; color:#fff; border:none; border-radius:8px;
    padding:10px 14px; font-size:14px; font-weight:600; text-decoration:none; cursor:pointer; text-align:center;
  }}
  button.sec, a.btn.sec {{ background:#21262d; border:1px solid #30363d; color:#e6edf3; }}
  button.blue, a.btn.blue {{ background:#1f6feb; }}
  button.danger {{ background:#da3633; }}
  input[type=text] {{
    width:100%; background:#0d1117; color:#e6edf3; border:1px solid #30363d;
    border-radius:8px; padding:10px; font-size:14px; margin-top:6px;
  }}
  pre {{
    background:#010409; color:#c9d1d9; border:1px solid #30363d; border-radius:8px;
    padding:10px; font-size:11px; overflow:auto; max-height:240px; white-space:pre-wrap; word-break:break-word;
  }}
  .small {{ font-size:12px; color:#8b949e; margin-top:6px; }}
</style>
</head>
<body>
  <h1>SaladCloud × Google Antigravity <span style="font-size:12px;color:#8b949e">v1.0.3</span></h1>

  <div class="card">
    <h2>System & Skill Readiness</h2>
    <div class="grid" id="statusGrid">
      <div class="badge">Loading status...</div>
    </div>
    <div class="row" style="margin-top:10px">
      <a class="btn blue" href="https://antigravity.google.com" target="_blank">Open Antigravity Web ↗</a>
      <a class="btn sec" id="audioLink" href="#" target="_blank">Voice Previews (.mp3/.wav)</a>
      <a class="btn sec" id="videosLink" href="#" target="_blank">Rendered MP4s / PNGs</a>
      <a class="btn sec" id="allFilesLink" href="#" target="_blank">All /workspace Files</a>
    </div>
    <div id="errBox" style="display:none; margin-top:10px;">
      <div class="small err">Install / Runtime Diagnostics:</div>
      <pre id="errLog"></pre>
    </div>
  </div>

  <div class="card">
    <h2>1. Google Account Sign-In (Antigravity Tokens)</h2>
    <div class="row">
      <button onclick="startLogin()">Start Google Sign-In</button>
      <button class="sec" onclick="checkLogin()">Check Auth</button>
    </div>
    <div id="oauthBox" style="display:none; margin-top:10px;">
      <a id="oauthLink" class="btn blue" href="#" target="_blank" style="width:100%">Tap Here to Sign In with Google ↗</a>
      <div class="small">After signing in on Google, copy the authorization code and paste it below:</div>
    </div>
    <input type="text" id="ptyInput" placeholder="Paste Google authorization code (or terminal reply)...">
    <div class="row">
      <button class="blue" onclick="sendInput()">Send Code / Enter</button>
      <button class="sec" onclick="exportBackup()">Export Auth Backup</button>
    </div>
    <div id="msgBox" class="small"></div>
    <pre id="ptyLog">(no login session output yet)</pre>
  </div>

  <div class="card">
    <h2>2. Remote Control Connection (antigravity.google.com)</h2>
    <input type="text" id="deviceName" value="{dev_esc}" placeholder="Device name (e.g. salad-3090)">
    <div class="row">
      <button onclick="startRemote()">Start Remote Control</button>
      <button class="sec" onclick="startRemoteTui()">Fallback PTY Mode</button>
      <button class="danger" onclick="stopRemote()">Stop</button>
    </div>
    <div id="remoteMsg" class="small"></div>
    <pre id="remoteStatus">Checking...</pre>
  </div>

<script>
const TOKEN = {tok_js};
const qs = TOKEN ? ("?token=" + encodeURIComponent(TOKEN)) : "";
const tokParam = TOKEN ? ("&token=" + encodeURIComponent(TOKEN)) : "";
document.getElementById("audioLink").href = "/files?html=1&ext=.mp3,.wav" + tokParam;
document.getElementById("videosLink").href = "/files?html=1&ext=.mp4,.png" + tokParam;
document.getElementById("allFilesLink").href = "/files?html=1" + tokParam;

async function api(path, body) {{
  const opts = body !== undefined
    ? {{ method: "POST", headers: {{ "Content-Type": "application/json" }}, body: JSON.stringify(body) }}
    : {{ method: "GET" }};
  const r = await fetch(path + qs, opts);
  const txt = await r.text();
  if (!r.ok) {{
    throw new Error(`HTTP ${{r.status}}: ${{txt.slice(0, 160)}}`);
  }}
  return JSON.parse(txt);
}}

function pill(label, state, text) {{
  const cls = state === "ok" ? "ok" : (state === "err" ? "err" : "warn");
  return `<div class="badge"><div>${{label}}</div><div class="${{cls}}">${{text}}</div></div>`;
}}

function stateOf(ready, phase) {{
  if (ready) return "ok";
  if (phase === "failed") return "err";
  return "warn";
}}

async function refresh() {{
  try {{
    const d = await api("/api/status");
    const grid = document.getElementById("statusGrid");
    grid.innerHTML = [
      pill("GPU VRAM Free", d.vram_free_mib > 10000 ? "ok" : "warn", `${{d.gpu_name || "?"}} (${{d.vram_free_mib}}/${{d.vram_total_mib}} MiB)`),
      pill("Render GPU Mode", d.is_wsl2 ? "warn" : "ok", d.render_gpu_mode || "checking"),
      pill("Antigravity CLI", stateOf(d.agy_ready, d.agy_phase), d.agy_ready ? (d.agy_version || "ready") : d.agy_phase),
      pill("Google Sign-In", d.agy_logged_in ? "ok" : "warn", d.agy_logged_in ? "Signed In" : "Not signed in"),
      pill("Remote Control", d.remote_running ? "ok" : "warn", d.remote_running ? `Online (${{d.remote_device_name}})` : "Offline"),
      pill("Blender 5.2 + Ricks", stateOf(d.ricks_ready, d.ricks_phase), d.ricks_ready ? (d.blender_version || "ready") : d.ricks_phase),
      pill("Cartoon Shorts Skill", stateOf(d.cartoon_skill_ready, d.cartoon_skill_phase), d.cartoon_skill_ready ? "Ready" : d.cartoon_skill_phase),
      pill("Animation Skills", stateOf(d.anim_skills_ready, d.anim_skills_phase), d.anim_skills_ready ? "Ready" : d.anim_skills_phase),
      pill("Fish Audio Key", d.fish_api_key_set ? "ok" : "warn", d.fish_api_key_set ? "Configured" : "Not set"),
      pill("Cloudflare Tunnel", stateOf(d.tunnel_ready, d.tunnel_phase), d.tunnel_ready ? "Ready" : d.tunnel_phase),
      pill("Disk Free", d.disk_free_gb > 15 ? "ok" : "warn", `${{d.disk_free_gb}} GB free`)
    ].join("");

    document.getElementById("ptyLog").textContent = d.pty_buffer || "(no terminal output yet)";
    document.getElementById("remoteStatus").textContent = d.remote_status_text || "(no status)";

    const errs = [];
    if (d.agy_error) errs.push("[agy] " + d.agy_error);
    if (d.ricks_error) errs.push("[ricks] " + d.ricks_error);
    if (d.cartoon_skill_error) errs.push("[cartoon_skill] " + d.cartoon_skill_error);
    if (d.anim_skills_error) errs.push("[anim_skills] " + d.anim_skills_error);
    const errBox = document.getElementById("errBox");
    if (errs.length > 0) {{
      errBox.style.display = "block";
      document.getElementById("errLog").textContent = errs.join("\\n\\n");
    }} else {{
      errBox.style.display = "none";
    }}

    const oauthBox = document.getElementById("oauthBox");
    if (d.pty_auth_url) {{
      oauthBox.style.display = "block";
      document.getElementById("oauthLink").href = d.pty_auth_url;
    }} else {{
      oauthBox.style.display = "none";
    }}
  }} catch (e) {{
    console.error(e);
    const grid = document.getElementById("statusGrid");
    if (grid) {{
      grid.innerHTML = pill("Status Error", "err", String(e && e.message ? e.message : e));
    }}
  }}
}}

async function startLogin() {{
  document.getElementById("msgBox").textContent = "Launching agy login --no-browser...";
  const res = await api("/api/agy/login/start", {{}});
  document.getElementById("msgBox").textContent = res.message || JSON.stringify(res);
  refresh();
}}

async function sendInput() {{
  const box = document.getElementById("ptyInput");
  const val = box.value;
  const res = await api("/api/agy/login/input", {{ text: val }});
  box.value = "";
  document.getElementById("msgBox").textContent = res.message || JSON.stringify(res);
  setTimeout(refresh, 800);
}}

async function checkLogin() {{
  const res = await api("/api/agy/login/check", {{}});
  document.getElementById("msgBox").textContent = res.logged_in ? "Signed in!" : "Not signed in yet.";
  refresh();
}}

async function startRemote() {{
  const name = document.getElementById("deviceName").value.trim() || "salad-3090";
  document.getElementById("remoteMsg").textContent = "Starting Remote Control daemon...";
  const res = await api("/api/agy/remote/start", {{ device_name: name }});
  document.getElementById("remoteMsg").textContent = res.message || JSON.stringify(res);
  refresh();
}}

async function startRemoteTui() {{
  document.getElementById("remoteMsg").textContent = "Starting fallback PTY agy --remote-control...";
  const res = await api("/api/agy/remote/tui", {{}});
  document.getElementById("remoteMsg").textContent = res.message || JSON.stringify(res);
  refresh();
}}

async function stopRemote() {{
  const res = await api("/api/agy/remote/stop", {{}});
  document.getElementById("remoteMsg").textContent = res.message || JSON.stringify(res);
  refresh();
}}

async function exportBackup() {{
  const res = await api("/api/agy/auth/export", {{}});
  if (res.ok && res.b64) {{
    try {{ await navigator.clipboard.writeText(res.b64); }} catch (_) {{}}
    document.getElementById("msgBox").textContent = "Auth backup copied (length " + res.b64.length + "). Treat like a password! Optional env var: AGY_AUTH_B64";
  }} else {{
    document.getElementById("msgBox").textContent = res.message || "Export failed.";
  }}
}}

refresh();
setInterval(refresh, 3000);
</script>
</body>
</html>"""


# ==============================================================================
# FastAPI App (/health, /agy, /api/*, /files/*)
# ==============================================================================
@asynccontextmanager
async def lifespan(_app: FastAPI):
    log(
        f"Config agy_salad_server v1.0.3 | device={AGY_DEVICE_NAME} | "
        f"anim_skills={INSTALL_ANIMATION_SKILLS} (voice={ANIMATION_SKILLS_VOICE}) | "
        f"ricks_skill={INSTALL_RICKS_SKILL} (blender={BLENDER_VERSION}) | "
        f"cartoon_skill={INSTALL_CARTOON_SHORTS_SKILL} | "
        f"cloudflared={ENABLE_CLOUDFLARED} (mode={RUNTIME['tunnel_mode']})"
    )
    threading.Thread(target=bootstrap_worker, daemon=True).start()
    if ENABLE_CLOUDFLARED:
        threading.Thread(target=run_cloudflared_supervisor, daemon=True).start()
    yield
    stop_cloudflared()
    with PTY_LOCK:
        _close_pty_locked()


app = FastAPI(title="SaladCloud Google Antigravity + Render Workstation", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/")
async def root():
    return RedirectResponse(url="/health")


@app.get("/health")
def health() -> JSONResponse:
    refresh_hw_stats()
    return JSONResponse(
        status_code=200,
        content={
            "status": "ok",
            "service": RUNTIME["service"],
            "version": RUNTIME["version"],
            "phase": RUNTIME["phase"],
            "gpu_name": RUNTIME["gpu_name"],
            "vram_free_mib": RUNTIME["vram_free_mib"],
            "vram_total_mib": RUNTIME["vram_total_mib"],
            "ram_total_gib": RUNTIME["ram_total_gib"],
            "disk_free_gb": RUNTIME["disk_free_gb"],
            "is_wsl2": RUNTIME["is_wsl2"],
            "render_gpu_mode": RUNTIME["render_gpu_mode"],
            "agy_ready": RUNTIME["agy_ready"],
            "agy_phase": RUNTIME["agy_phase"],
            "agy_version": RUNTIME["agy_version"],
            "agy_logged_in": RUNTIME["agy_logged_in"],
            "remote_running": RUNTIME["remote_running"],
            "remote_device_name": RUNTIME["remote_device_name"],
            "anim_skills_ready": RUNTIME["anim_skills_ready"],
            "anim_skills_phase": RUNTIME["anim_skills_phase"],
            "ricks_ready": RUNTIME["ricks_ready"],
            "ricks_phase": RUNTIME["ricks_phase"],
            "cartoon_skill_ready": RUNTIME["cartoon_skill_ready"],
            "cartoon_skill_phase": RUNTIME["cartoon_skill_phase"],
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


@app.get("/agy")
async def agy_dashboard(
    request: Request,
    token: Optional[str] = Query(default=None),
    authorization: Optional[str] = Header(default=None),
) -> HTMLResponse:
    verify_admin_auth(authorization, token)
    _remember_request_origin(request)
    return HTMLResponse(_render_agy_dashboard(token or ""))


@app.get("/api/status")
def api_status(
    token: Optional[str] = Query(default=None),
    authorization: Optional[str] = Header(default=None),
) -> JSONResponse:
    verify_admin_auth(authorization, token)
    refresh_hw_stats()
    with PTY_LOCK:
        pty_buf = PTY_STATE["buffer"]
        pty_url = PTY_STATE["auth_url"]
        pty_active = PTY_STATE["active"]
    return JSONResponse(
        {
            "gpu_name": RUNTIME["gpu_name"],
            "vram_free_mib": RUNTIME["vram_free_mib"],
            "vram_total_mib": RUNTIME["vram_total_mib"],
            "disk_free_gb": RUNTIME["disk_free_gb"],
            "is_wsl2": RUNTIME["is_wsl2"],
            "render_gpu_mode": RUNTIME["render_gpu_mode"],
            "agy_ready": RUNTIME["agy_ready"],
            "agy_phase": RUNTIME["agy_phase"],
            "agy_version": RUNTIME["agy_version"],
            "agy_error": RUNTIME["agy_error"],
            "agy_logged_in": RUNTIME["agy_logged_in"],
            "remote_running": RUNTIME["remote_running"],
            "remote_device_name": RUNTIME["remote_device_name"],
            "remote_status_text": RUNTIME["remote_status_text"],
            "anim_skills_ready": RUNTIME["anim_skills_ready"],
            "anim_skills_phase": RUNTIME["anim_skills_phase"],
            "anim_skills_error": RUNTIME["anim_skills_error"],
            "ricks_ready": RUNTIME["ricks_ready"],
            "ricks_phase": RUNTIME["ricks_phase"],
            "ricks_error": RUNTIME["ricks_error"],
            "cartoon_skill_ready": RUNTIME["cartoon_skill_ready"],
            "cartoon_skill_phase": RUNTIME["cartoon_skill_phase"],
            "cartoon_skill_error": RUNTIME["cartoon_skill_error"],
            "blender_version": RUNTIME["blender_version"],
            "fish_api_key_set": bool(os.getenv("FISH_API_KEY", "").strip()),
            "tunnel_ready": RUNTIME["tunnel_ready"],
            "tunnel_phase": RUNTIME["tunnel_phase"],
            "tunnel_url": RUNTIME["tunnel_url"],
            "pty_active": pty_active,
            "pty_auth_url": pty_url,
            "pty_buffer": pty_buf,
        }
    )


@app.post("/api/agy/login/start")
async def api_login_start(
    token: Optional[str] = Query(default=None),
    authorization: Optional[str] = Header(default=None),
) -> JSONResponse:
    verify_admin_auth(authorization, token)
    agy_bin = find_agy_bin()
    if not agy_bin:
        return JSONResponse({"ok": False, "message": "agy CLI is still installing. Wait ~30s."})
    ok, msg = start_pty_session([agy_bin, "login", "--no-browser"], kind="login")
    return JSONResponse({"ok": ok, "message": msg})


@app.post("/api/agy/login/input")
async def api_login_input(
    request: Request,
    token: Optional[str] = Query(default=None),
    authorization: Optional[str] = Header(default=None),
) -> JSONResponse:
    verify_admin_auth(authorization, token)
    body = await request.json()
    ok, msg = send_pty_input(str(body.get("text", "")), append_newline=True)
    return JSONResponse({"ok": ok, "message": msg})


@app.post("/api/agy/login/check")
async def api_login_check(
    token: Optional[str] = Query(default=None),
    authorization: Optional[str] = Header(default=None),
) -> JSONResponse:
    verify_admin_auth(authorization, token)
    logged_in = check_agy_login_status()
    return JSONResponse({"ok": True, "logged_in": logged_in})


@app.post("/api/agy/remote/start")
async def api_remote_start(
    request: Request,
    token: Optional[str] = Query(default=None),
    authorization: Optional[str] = Header(default=None),
) -> JSONResponse:
    verify_admin_auth(authorization, token)
    body = await request.json()
    ok, msg = start_agy_remote_control(body.get("device_name"))
    return JSONResponse({"ok": ok, "message": msg})


@app.post("/api/agy/remote/tui")
async def api_remote_tui(
    token: Optional[str] = Query(default=None),
    authorization: Optional[str] = Header(default=None),
) -> JSONResponse:
    verify_admin_auth(authorization, token)
    agy_bin = find_agy_bin()
    if not agy_bin:
        return JSONResponse({"ok": False, "message": "agy CLI not installed yet."})
    ok, msg = start_pty_session([agy_bin, "--remote-control"], kind="remote_tui")
    if ok:
        RUNTIME["remote_running"] = True
        RUNTIME["remote_mode"] = "interactive-pty"
        RUNTIME["remote_status_text"] = "Interactive agy --remote-control PTY session active"
    return JSONResponse({"ok": ok, "message": msg})


@app.post("/api/agy/remote/stop")
async def api_remote_stop(
    token: Optional[str] = Query(default=None),
    authorization: Optional[str] = Header(default=None),
) -> JSONResponse:
    verify_admin_auth(authorization, token)
    ok, msg = stop_agy_remote_control()
    return JSONResponse({"ok": ok, "message": msg})


@app.post("/api/agy/auth/export")
async def api_auth_export(
    token: Optional[str] = Query(default=None),
    authorization: Optional[str] = Header(default=None),
) -> JSONResponse:
    verify_admin_auth(authorization, token)
    ok, val = export_agy_auth_b64()
    if ok:
        return JSONResponse({"ok": True, "b64": val})
    return JSONResponse({"ok": False, "message": val})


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
    verify_admin_auth(authorization, token)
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
    verify_admin_auth(authorization, token)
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


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=HOST,
        port=PORT,
        log_level="info",
        timeout_keep_alive=UVICORN_KEEPALIVE_SEC,
    )
