#!/usr/bin/env python3
"""
agy_colab_server.py (v1.2.2) — All-in-One Google Colab T4 & Linux Workspace Server
Fixes all Colab T4 issues:
- Defaults to port 8765 on Colab (avoids Colab's occupied port 8080)
- Symlinks /workspace -> Google Drive on Colab (keeps projects & auth persistent)
- Uses fast local /tmp for node_modules, Playwright Chromium, and temp render frames (protects 15 GB Drive)
- Installs Ubuntu shared X11/GL libs + Drive-cached Blender 5.2.6 LTS
- Bootstraps artemnovitckii/claude-animation-skills (Three.js, GSAP, Playwright, HyperFrames; skips 1 GB voice models)
- Installs Python audio/media stack (faster-whisper, scipy, soundfile, requests, pillow)
- Runs `agy --remote-control` inside a detached PTY (`script`) so Colab works WITHOUT systemd/D-Bus
- Generates & serves H.264/AAC MP4 (/pip.mp4) with HTTP Range for iOS/mobile PiP background keep-alive
"""
import base64
import html
import json
import mimetypes
import os
import pty
import re
import select
import shutil
import socketserver
import subprocess
import tarfile
import threading
import time
import urllib.parse
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from pathlib import Path

VERSION = "1.2.2"
IS_COLAB = os.path.exists("/content") or "COLAB_RELEASE_TAG" in os.environ
PORT = int(os.environ.get("PORT", "8765" if IS_COLAB else "8080"))
DRIVE_ROOT = Path("/content/drive/MyDrive")
DRIVE_MOUNTED = DRIVE_ROOT.exists()

# Persistent workspace on Drive; heavy ephemeral caches/deps stay in local /tmp
if IS_COLAB and DRIVE_MOUNTED:
    DRIVE_WS = DRIVE_ROOT / os.environ.get("DRIVE_WORKSPACE_DIR", "agy_workspace")
    DRIVE_CACHE = DRIVE_ROOT / os.environ.get("DRIVE_CACHE_DIR", "agy_cache")
    DRIVE_WS.mkdir(parents=True, exist_ok=True)
    DRIVE_CACHE.mkdir(parents=True, exist_ok=True)
    ws_link = Path("/workspace")
    if ws_link.is_symlink() or not ws_link.exists():
        if ws_link.is_symlink() and ws_link.resolve() != DRIVE_WS.resolve():
            ws_link.unlink()
        if not ws_link.exists():
            ws_link.symlink_to(DRIVE_WS)
    WORKSPACE = Path("/workspace")
    CACHE_DIR = DRIVE_CACHE
else:
    WORKSPACE = Path(os.environ.get("WORKSPACE", "/workspace"))
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    CACHE_DIR = WORKSPACE / "_cache"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

LOCAL_TMP = Path("/tmp/agy_local")
LOCAL_TMP.mkdir(parents=True, exist_ok=True)
PLAYWRIGHT_DIR = Path(os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "/tmp/ms-playwright"))
os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(PLAYWRIGHT_DIR)
os.environ["TMPDIR"] = str(LOCAL_TMP)

HOME = Path.home()
os.environ["PATH"] = f"{HOME / '.local/bin'}:/usr/local/bin:{os.environ.get('PATH', '')}"

ACCESS_TOKEN = os.environ.get("ACCESS_TOKEN") or base64.urlsafe_b64encode(os.urandom(18)).decode().rstrip("=")
AGY_DEVICE_NAME = os.environ.get("AGY_DEVICE_NAME", "colab-t4" if IS_COLAB else "salad-gpu")
BLENDER_VER = os.environ.get("BLENDER_VER", "5.2.6")
INSTALL_BLENDER = os.environ.get("INSTALL_BLENDER", "1") == "1"
INSTALL_ANIMATION_SKILLS = os.environ.get("INSTALL_ANIMATION_SKILLS", "1") == "1"
INSTALL_ANIM_KIT_DEPS = os.environ.get("INSTALL_ANIM_KIT_DEPS", "1") == "1"
INSTALL_RICKS_CLIP = os.environ.get("INSTALL_RICKS_CLIP", "1") == "1"
INSTALL_CARTOON_KIT = os.environ.get("INSTALL_CARTOON_KIT", "1") == "1"
INSTALL_AUDIO_DEPS = os.environ.get("INSTALL_AUDIO_DEPS", "1") == "1"
ENABLE_TUNNEL = os.environ.get("ENABLE_CLOUDFLARE_TUNNEL", "0" if IS_COLAB else "1") == "1"

PIP_MP4_PATH = CACHE_DIR / "pip_keepalive.mp4"
AGY_REMOTE_LOG = Path("/content/agy_remote.log" if IS_COLAB else "/tmp/agy_remote.log")

STATE = {
    "version": VERSION,
    "mode": "colab" if IS_COLAB else "linux",
    "port": PORT,
    "drive_mounted": DRIVE_MOUNTED,
    "setup_step": "initializing",
    "setup_done": False,
    "pip_ready": False,
    "anim_kit_ready": False,
    "audio_deps_ready": False,
    "tunnel_url": None,
    "oauth_url": None,
    "oauth_log": "",
    "last_error": None,
}
STATE_LOCK = threading.Lock()


def set_step(step):
    with STATE_LOCK:
        STATE["setup_step"] = step
    print(f"[setup] {step}", flush=True)


def set_error(msg):
    with STATE_LOCK:
        STATE["last_error"] = msg
    print(f"[error] {msg}", flush=True)


def find_agy():
    for cand in (shutil.which("agy"), "/usr/local/bin/agy", str(HOME / ".local/bin/agy")):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def run_cmd(cmd, timeout=180, cwd=None, env=None):
    try:
        p = subprocess.run(
            cmd,
            shell=isinstance(cmd, str),
            cwd=cwd,
            env=env or os.environ.copy(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )
        return p.returncode, p.stdout.strip()
    except Exception as e:
        return -1, str(e)


def ensure_pip_mp4():
    """Generates a tiny iOS Safari-compatible H.264 + AAC MP4 for Picture-in-Picture backgrounding."""
    if PIP_MP4_PATH.exists() and PIP_MP4_PATH.stat().st_size > 10_000:
        with STATE_LOCK:
            STATE["pip_ready"] = True
        return True
    if not shutil.which("ffmpeg"):
        print("[pip] ffmpeg not found; installing ffmpeg...", flush=True)
        run_cmd("apt-get update -qq && apt-get install -y -qq ffmpeg", timeout=180)
    if not shutil.which("ffmpeg"):
        return False
    tmp = PIP_MP4_PATH.with_suffix(".tmp.mp4")
    cmds = [
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=0x0f1117:s=320x180:r=15:d=12",
            "-f", "lavfi", "-i", "color=c=0x3fb950:s=24x10:r=15:d=12",
            "-f", "lavfi", "-i", "sine=frequency=40:sample_rate=44100:duration=12",
            "-filter_complex", "[0:v]drawbox=x=10:y=10:w=300:h=160:color=0x238636:t=3[bg];[bg][1:v]overlay=x='20+mod(n*3,256)':y=85:shortest=1[v]",
            "-map", "[v]", "-map", "2:a",
            "-af", "volume=-55dB",
            "-c:v", "libx264", "-profile:v", "baseline", "-level", "3.0", "-pix_fmt", "yuv420p",
            "-g", "15", "-crf", "28",
            "-c:a", "aac", "-b:a", "32k", "-ac", "1", "-ar", "44100",
            "-movflags", "+faststart", "-shortest", str(tmp),
        ],
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=0x0f1117:s=320x180:r=15:d=12",
            "-f", "lavfi", "-i", "sine=frequency=40:sample_rate=44100:duration=12",
            "-af", "volume=-55dB",
            "-c:v", "libx264", "-profile:v", "baseline", "-level", "3.0", "-pix_fmt", "yuv420p",
            "-g", "15", "-crf", "28",
            "-c:a", "aac", "-b:a", "32k", "-ac", "1", "-ar", "44100",
            "-movflags", "+faststart", "-shortest", str(tmp),
        ],
    ]
    for cmd in cmds:
        rc, out = run_cmd(cmd, timeout=60)
        if rc == 0 and tmp.exists() and tmp.stat().st_size > 10_000:
            tmp.replace(PIP_MP4_PATH)
            with STATE_LOCK:
                STATE["pip_ready"] = True
            print(f"[pip] Ready: {PIP_MP4_PATH} ({PIP_MP4_PATH.stat().st_size // 1024} KB)", flush=True)
            return True
    return False


def gpu_info():
    rc, out = run_cmd(
        "nvidia-smi --query-gpu=name,memory.free,memory.total,driver_version --format=csv,noheader,nounits",
        timeout=10,
    )
    info = {
        "name": "None",
        "vram_free_mib": 0,
        "vram_total_mib": 0,
        "driver_version": "unknown",
        "recommended_cycles": "CPU",
        "wsl2_dxg": os.path.exists("/dev/dxg"),
        "egl_mode": "unknown",
    }
    if rc == 0 and out:
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        if len(parts) >= 4:
            info["name"] = parts[0]
            info["vram_free_mib"] = int(float(parts[1]))
            info["vram_total_mib"] = int(float(parts[2]))
            info["driver_version"] = parts[3]
            try:
                major = int(parts[3].split(".")[0])
            except Exception:
                major = 0
            has_rt = any(k in parts[0].upper() for k in ("RTX", "T4", "L4", "A10", "A40", "L40"))
            info["recommended_cycles"] = "OPTIX" if (has_rt and major >= 575) else "CUDA"
    if info["wsl2_dxg"] and not os.path.exists("/usr/lib/wsl/lib"):
        info["egl_mode"] = "WSL2_CPU_FALLBACK (use Cycles GPU)"
    elif any(Path("/usr/share/glvnd/egl_vendor.d").glob("*nvidia*")):
        info["egl_mode"] = "NVIDIA_EGL_READY (EEVEE + Cycles GPU)"
    else:
        info["egl_mode"] = "Mesa/Headless (verify EEVEE vs Cycles GPU)"
    return info


def disk_info():
    st = shutil.disk_usage(WORKSPACE)
    st_tmp = shutil.disk_usage("/tmp")
    return {
        "workspace_free_gb": round(st.free / (1024 ** 3), 2),
        "workspace_total_gb": round(st.total / (1024 ** 3), 2),
        "local_tmp_free_gb": round(st_tmp.free / (1024 ** 3), 2),
    }


def download_file(url, dest: Path):
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/128.0 Safari/537.36"},
    )
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=240) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1024 * 1024)
    tmp.replace(dest)


def install_system_libs():
    set_step("installing system libs (Blender GL/X11 + Chromium deps)")
    pkgs = (
        "ffmpeg libass9 libxkbcommon0 libsm6 libxi6 libxxf86vm1 libxfixes3 "
        "libgl1 libxrender1 libnss3 libatk1.0-0 libatk-bridge2.0-0 libcups2 "
        "libdrm2 libgbm1 libasound2t64 || apt-get install -y -qq "
        "ffmpeg libxkbcommon0 libsm6 libxi6 libxxf86vm1 libxfixes3 libgl1 libxrender1"
    )
    run_cmd(
        f"DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq {pkgs}",
        timeout=240,
    )


def install_blender():
    rc, out = run_cmd("blender --version", timeout=10) if shutil.which("blender") else (-1, "")
    if rc == 0 and "Blender" in out:
        return
    set_step(f"installing Blender {BLENDER_VER} LTS")
    tar_name = f"blender-{BLENDER_VER}-linux-x64.tar.xz"
    cached_tar = CACHE_DIR / tar_name
    if not cached_tar.exists() or cached_tar.stat().st_size < 100_000_000:
        urls = [
            f"https://download.blender.org/release/Blender5.2/{tar_name}",
            f"https://mirror.yandex.ru/mirrors/blender/Blender5.2/{tar_name}",
        ]
        last_err = None
        for u in urls:
            try:
                print(f"[setup] Downloading {u} -> {cached_tar}", flush=True)
                download_file(u, cached_tar)
                last_err = None
                break
            except Exception as e:
                last_err = e
                print(f"[setup] Mirror failed ({u}): {e}", flush=True)
        if last_err:
            set_error(f"Blender download failed: {last_err}")
            return
    opt_dir = Path("/opt") / f"blender-{BLENDER_VER}-linux-x64"
    if not (opt_dir / "blender").exists():
        print(f"[setup] Extracting {cached_tar} -> /opt/", flush=True)
        rc, out = run_cmd(f"tar -xf '{cached_tar}' -C /opt", timeout=300)
        if rc != 0:
            set_error(f"Blender extract failed: {out[-300:]}")
            return
    link = Path("/usr/local/bin/blender")
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(opt_dir / "blender")
    rc, out = run_cmd("blender --version", timeout=15)
    if rc == 0:
        print("[setup] Blender ready:", out.splitlines()[0], flush=True)
    else:
        set_error(f"Blender installed but failed --version: {out[-250:]}")


def install_agy():
    if find_agy():
        return
    set_step("installing Antigravity CLI (agy)")
    rc, out = run_cmd("curl -fsSL https://antigravity.google/cli/install.sh | bash", timeout=180)
    if rc != 0:
        set_error(f"agy install failed: {out[-300:]}")


def restore_auth_from_cache():
    backup = CACHE_DIR / "agy_auth_backup.tar.gz"
    if backup.exists() and not (HOME / ".gemini").exists():
        try:
            with tarfile.open(backup, "r:gz") as tf:
                tf.extractall(HOME)
            print(f"[auth] Restored ~/.gemini from {backup}", flush=True)
            return True
        except Exception as e:
            print(f"[auth] Restore failed: {e}", flush=True)
    return False


def backup_auth_to_cache():
    gemini_dir = HOME / ".gemini"
    if not gemini_dir.exists():
        return False, "~/.gemini does not exist yet (sign in first)"
    backup = CACHE_DIR / "agy_auth_backup.tar.gz"
    tmp = backup.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        tf.add(gemini_dir, arcname=".gemini")
    tmp.replace(backup)
    return True, str(backup)


def install_skills_and_kits():
    repos = []
    if INSTALL_ANIMATION_SKILLS:
        repos.append(("https://github.com/artemnovitckii/claude-animation-skills.git", WORKSPACE / "claude-animation-skills"))
    if INSTALL_RICKS_CLIP:
        repos.append(("https://github.com/JosuaZxz/ricks-clip-skill.git", WORKSPACE / "ricks-clip-skill"))
    for url, dst in repos:
        if not dst.exists():
            set_step(f"cloning {dst.name}")
            rc, out = run_cmd(f"git clone --depth 1 '{url}' '{dst}'", timeout=180)
            if rc != 0:
                print(f"[setup] Clone warning for {dst.name}: {out[-200:]}", flush=True)

    if INSTALL_CARTOON_KIT:
        kit_dir = WORKSPACE / "cartoon-kit"
        zip_candidates = [CACHE_DIR / "Cartoon_Shorts_Skill.zip", WORKSPACE / "Cartoon_Shorts_Skill.zip"]
        if not kit_dir.exists():
            for z in zip_candidates:
                if z.exists():
                    set_step("extracting Cartoon_Shorts_Skill.zip")
                    kit_dir.mkdir(parents=True, exist_ok=True)
                    run_cmd(f"unzip -qo '{z}' -d '{kit_dir}'", timeout=180)
                    break

    # Bootstrap claude-animation-skills (Three.js, GSAP, Playwright Chromium, HyperFrames) in local /tmp
    # Skips the 1 GB local voice models (we use Fish Audio) and keeps heavy deps off 15 GB Google Drive
    anim_dir = WORKSPACE / "claude-animation-skills"
    if INSTALL_ANIM_KIT_DEPS and anim_dir.exists():
        set_step("bootstrapping /roblox & /low-poly kit into /tmp (Three.js + GSAP + Playwright)")
        kit_dir = anim_dir / "kit"
        kit_dir.mkdir(parents=True, exist_ok=True)

        tmp_nm = Path("/tmp/anim_kit_node_modules")
        tmp_nm.mkdir(parents=True, exist_ok=True)
        nm_link = kit_dir / "node_modules"
        if not nm_link.exists() and not nm_link.is_symlink():
            try:
                nm_link.symlink_to(tmp_nm)
            except OSError:
                pass

        env = os.environ.copy()
        env["ANIM_IPV4"] = "1"
        env["PLAYWRIGHT_BROWSERS_PATH"] = str(PLAYWRIGHT_DIR)

        install_sh = anim_dir / "install.sh"
        setup_sh = kit_dir / "setup.sh"
        if install_sh.exists():
            rc, out = run_cmd(f"bash '{install_sh}'", timeout=420, cwd=str(anim_dir), env=env)
        elif setup_sh.exists():
            rc, out = run_cmd(f"bash '{setup_sh}'", timeout=420, cwd=str(kit_dir), env=env)
        else:
            rc, out = -1, "install.sh/setup.sh not found"

        if not PLAYWRIGHT_DIR.exists() or not any(PLAYWRIGHT_DIR.glob("chromium*")):
            run_cmd("npx -y playwright install chromium", timeout=300, cwd=str(kit_dir), env=env)

        kit_ok = (kit_dir / "node_modules" / "three").exists() or (kit_dir / "vendor" / "gsap.min.js").exists() or rc == 0
        with STATE_LOCK:
            STATE["anim_kit_ready"] = bool(kit_ok)
        if not kit_ok:
            print(f"[setup] anim kit warning (rc={rc}): {out[-350:]}", flush=True)
        else:
            print("[setup] /roblox & /low-poly kit ready (local /tmp Chromium + node_modules)", flush=True)


def install_audio_deps():
    if not INSTALL_AUDIO_DEPS:
        return
    set_step("checking Python audio/Whisper stack (faster-whisper, scipy, soundfile)")
    rc, _ = run_cmd("python3 -c 'import faster_whisper, scipy, soundfile, requests, PIL'", timeout=20)
    if rc != 0:
        rc, out = run_cmd(
            "pip install -q --no-cache-dir faster-whisper soundfile scipy requests pillow",
            timeout=300,
        )
        if rc != 0:
            print(f"[setup] pip audio warning: {out[-250:]}", flush=True)
    with STATE_LOCK:
        STATE["audio_deps_ready"] = (rc == 0)


def agy_daemon_status():
    agy_bin = find_agy()
    if not agy_bin:
        return {"installed": False, "running": False, "path": None, "raw": "agy not installed"}
    rc_p, out_p = run_cmd("pgrep -af 'agy --remote-control'", timeout=5)
    if rc_p == 0 and out_p:
        return {"installed": True, "running": True, "path": agy_bin, "mode": "pty", "raw": out_p.splitlines()[0]}
    rc, out = run_cmd(f"'{agy_bin}' remote-control status", timeout=10)
    running = rc == 0 and any(k in out.lower() for k in ("running", "connected", "active"))
    return {"installed": True, "running": running, "path": agy_bin, "mode": "daemon", "raw": out}


def agy_start_daemon():
    agy_bin = find_agy()
    if not agy_bin:
        return False, "agy not installed"
    env = os.environ.copy()
    env["AGY_DEVICE_NAME"] = AGY_DEVICE_NAME
    env["TERM"] = "xterm-256color"

    # On Colab / containers without systemd user bus, spawn `agy --remote-control` inside a detached PTY
    if IS_COLAB or not Path("/run/systemd/system").exists():
        run_cmd("pkill -f 'agy --remote-control'", timeout=5)
        time.sleep(0.5)
        subprocess.Popen(
            ["script", "-q", "-f", "-c", f"'{agy_bin}' --remote-control", str(AGY_REMOTE_LOG)],
            cwd=str(WORKSPACE),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        time.sleep(3)
        rc_p, out_p = run_cmd("pgrep -af 'agy --remote-control'", timeout=5)
        tail = AGY_REMOTE_LOG.read_text(errors="replace")[-400:] if AGY_REMOTE_LOG.exists() else ""
        return (rc_p == 0), (tail or out_p or "started PTY remote-control")

    p = subprocess.run(
        [agy_bin, "remote-control", "start"],
        cwd=str(WORKSPACE),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=30,
    )
    return p.returncode == 0, p.stdout.strip()


def agy_stop_daemon():
    run_cmd("pkill -f 'agy --remote-control'", timeout=5)
    agy_bin = find_agy()
    if agy_bin and Path("/run/systemd/system").exists():
        rc, out = run_cmd(f"'{agy_bin}' remote-control stop", timeout=15)
        return rc == 0, out
    return True, "stopped"


def start_pty_login():
    agy_bin = find_agy()
    if not agy_bin:
        return

    def _worker():
        with STATE_LOCK:
            STATE["oauth_url"] = None
            STATE["oauth_log"] = "Starting agy login PTY...\n"
        master, slave = pty.openpty()
        proc = subprocess.Popen(
            [agy_bin, "login", "--no-browser"],
            cwd=str(WORKSPACE),
            stdin=slave,
            stdout=slave,
            stderr=slave,
            close_fds=True,
        )
        os.close(slave)
        buf = ""
        deadline = time.time() + 180
        try:
            while time.time() < deadline and proc.poll() is None:
                r, _, _ = select.select([master], [], [], 1.0)
                if r:
                    chunk = os.read(master, 4096).decode("utf-8", errors="replace")
                    buf += chunk
                    clean = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", buf)
                    m = re.search(r"https://accounts\.google\.com\S+|https://antigravity\.google\S+", clean)
                    with STATE_LOCK:
                        STATE["oauth_log"] = clean[-2000:]
                        if m:
                            STATE["oauth_url"] = m.group(0).rstrip(").,]")
                    if "signed in" in clean.lower() or "authenticated" in clean.lower():
                        backup_auth_to_cache()
                        break
        finally:
            try:
                os.close(master)
            except OSError:
                pass
            if proc.poll() is None:
                proc.terminate()

    threading.Thread(target=_worker, daemon=True).start()


def start_tunnel_supervisor():
    if not ENABLE_TUNNEL:
        return

    def _run():
        cf = shutil.which("cloudflared") or "/usr/local/bin/cloudflared"
        if not os.path.exists(cf):
            try:
                download_file(
                    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
                    Path(cf),
                )
                os.chmod(cf, 0o755)
            except Exception as e:
                set_error(f"cloudflared download failed: {e}")
                return
        while True:
            proc = subprocess.Popen(
                [cf, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{PORT}"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            for line in proc.stdout:
                m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
                if m:
                    with STATE_LOCK:
                        STATE["tunnel_url"] = m.group(0)
                    print(f"[tunnel] Public URL: {m.group(0)}/agy?token={ACCESS_TOKEN}", flush=True)
            proc.wait()
            time.sleep(5)

    threading.Thread(target=_run, daemon=True).start()


def bootstrap_worker():
    try:
        ensure_pip_mp4()
        restore_auth_from_cache()
        install_agy()
        install_system_libs()
        if INSTALL_BLENDER:
            install_blender()
        install_skills_and_kits()
        install_audio_deps()
        if (HOME / ".gemini").exists():
            set_step("starting agy --remote-control (PTY)")
            ok, msg = agy_start_daemon()
            print(f"[agy] remote-control start ({ok}): {msg[:200]}", flush=True)
        else:
            print("[agy] Not signed in yet (~/.gemini missing); sign in via Colab cell first.", flush=True)
        with STATE_LOCK:
            STATE["setup_step"] = "ready"
            STATE["setup_done"] = True
        print("[setup] ALL READY — workspace, kits, Blender & Antigravity bootstrap complete.", flush=True)
    except Exception as e:
        set_error(str(e))
        with STATE_LOCK:
            STATE["setup_step"] = "error"


def build_status():
    with STATE_LOCK:
        st = dict(STATE)
    bl_rc, bl_out = run_cmd("blender --version", timeout=10) if shutil.which("blender") else (-1, "not installed")
    return {
        **st,
        "device_name": AGY_DEVICE_NAME,
        "workspace": str(WORKSPACE),
        "cache_dir": str(CACHE_DIR),
        "playwright_dir": str(PLAYWRIGHT_DIR),
        "gpu": gpu_info(),
        "disk": disk_info(),
        "blender": bl_out.splitlines()[0] if bl_rc == 0 and bl_out else "not installed",
        "fish_key_configured": bool(os.environ.get("FISH_API_KEY")),
        "skills": {
            "claude_animation_skills": (WORKSPACE / "claude-animation-skills").exists(),
            "anim_kit_ready": st["anim_kit_ready"],
            "ricks_clip_skill": (WORKSPACE / "ricks-clip-skill").exists(),
            "cartoon_kit": (WORKSPACE / "cartoon-kit").exists(),
        },
        "agy": agy_daemon_status(),
    }


DASHBOARD_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AGY Colab T4 Studio</title>
<style>
body{font-family:system-ui,-apple-system,sans-serif;background:#0f1117;color:#e6edf3;margin:0;padding:16px}
.card{background:#161b22;border:1px solid #30363d;border-radius:12px;padding:14px;margin-bottom:12px}
h1{font-size:18px;margin:0 0 8px} .grid{display:grid;grid-template-columns:1fr 1fr;gap:8px;font-size:13px}
.badge{display:inline-block;padding:3px 8px;border-radius:999px;font-size:12px;font-weight:600}
.ok{background:#123d2a;color:#3fb950} .warn{background:#3d2c12;color:#d29922}
button,a.btn{background:#238636;color:#fff;border:0;border-radius:8px;padding:9px 12px;font-size:13px;text-decoration:none;cursor:pointer;margin:4px 4px 0 0;display:inline-block}
button.sec,a.sec{background:#30363d}
video{width:100%;max-width:320px;border-radius:8px;background:#000;display:block;margin-top:8px}
</style></head><body>
<div class="card"><h1>AGY Studio (v1.2.2 — Colab T4 / Linux)</h1>
<div id="status">Loading...</div>
<div style="margin-top:10px">
  <button onclick="act('/api/agy/start')">Start Remote Control</button>
  <button class="sec" onclick="act('/api/agy/stop')">Stop</button>
  <button class="sec" onclick="act('/api/auth/backup')">Backup Auth to Drive</button>
  <a class="btn sec" id="filesLink" href="/files">Browse /files</a>
</div></div>
<div class="card">
  <b>Background Keep-Alive (Picture-in-Picture):</b>
  <video id="pipVid" playsinline webkit-playsinline controls loop preload="metadata"></video>
  <div style="margin-top:8px">
    <button onclick="startPiP()">Start Background PiP</button>
    <span id="pipStatus" style="font-size:12px;color:#8b949e;margin-left:8px"></span>
  </div>
</div>
<script>
const tok = new URLSearchParams(location.search).get('token') || '';
const qs = tok ? '?token=' + encodeURIComponent(tok) : '';
document.getElementById('filesLink').href = '/files' + qs;
const vid = document.getElementById('pipVid');
vid.src = '/pip.mp4' + qs;
async function startPiP(){
  const st = document.getElementById('pipStatus');
  try {
    vid.muted = false;
    await vid.play();
    if (typeof vid.webkitSetPresentationMode === 'function' && vid.webkitSupportsPresentationMode && vid.webkitSupportsPresentationMode('picture-in-picture')) {
      vid.webkitSetPresentationMode('picture-in-picture');
      st.textContent = 'PiP active (iOS Safari)';
    } else if (document.pictureInPictureEnabled && typeof vid.requestPictureInPicture === 'function') {
      await vid.requestPictureInPicture();
      st.textContent = 'PiP active';
    } else {
      st.textContent = 'Playing inline — tap the native PiP icon.';
    }
  } catch (e) { st.textContent = e.message; }
}
async function act(p){ const r = await fetch(p + qs, {method:'POST'}); alert(await r.text()); load(); }
async function load(){
  const r = await fetch('/api/status' + qs);
  const d = await r.json();
  const b = (ok,t)=>`<span class="badge ${ok?'ok':'warn'}">${t}</span>`;
  document.getElementById('status').innerHTML = `<div class="grid">
    <div><b>Mode:</b> ${d.mode} :${d.port} (Drive: ${d.drive_mounted?'Mounted':'Local'})</div>
    <div><b>Setup:</b> ${b(d.setup_done, d.setup_step)}</div>
    <div><b>GPU:</b> ${d.gpu.name} (${d.gpu.vram_free_mib}/${d.gpu.vram_total_mib} MiB free)</div>
    <div><b>Driver / Cycles:</b> ${d.gpu.driver_version} &rarr; ${b(true, d.gpu.recommended_cycles)}</div>
    <div><b>Blender:</b> ${d.blender}</div>
    <div><b>Antigravity:</b> ${b(d.agy.running, d.agy.running?'Connected':'Idle')} (${d.device_name})</div>
    <div><b>Roblox/LowPoly Kit:</b> ${b(d.skills.anim_kit_ready, d.skills.anim_kit_ready?'Ready (/tmp)':'Installing')}</div>
    <div><b>Disk Free:</b> Drive ${d.disk.workspace_free_gb} GB | /tmp ${d.disk.local_tmp_free_gb} GB</div>
  </div>`;
}
load(); setInterval(load, 5000);
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _authed(self, parsed):
        qs = urllib.parse.parse_qs(parsed.query)
        qtok = (qs.get("token") or [""])[0]
        auth = self.headers.get("Authorization", "")
        cookie = self.headers.get("Cookie", "")
        return qtok == ACCESS_TOKEN or auth == f"Bearer {ACCESS_TOKEN}" or f"agy_tok={ACCESS_TOKEN}" in cookie

    def _send_json(self, obj, code=200):
        raw = json.dumps(obj, indent=2).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if not self._authed(parsed):
            return self._send_json({"error": "unauthorized"}, 401)
        if parsed.path == "/api/agy/start":
            ok, msg = agy_start_daemon()
            return self._send_json({"ok": ok, "message": msg})
        if parsed.path == "/api/agy/stop":
            ok, msg = agy_stop_daemon()
            return self._send_json({"ok": ok, "message": msg})
        if parsed.path == "/api/agy/login":
            start_pty_login()
            return self._send_json({"ok": True, "message": "PTY login started"})
        if parsed.path == "/api/auth/backup":
            ok, msg = backup_auth_to_cache()
            return self._send_json({"ok": ok, "message": msg})
        return self._send_json({"error": "not found"}, 404)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/health":
            return self._send_json({"ok": True, "version": VERSION, "mode": STATE["mode"], "port": PORT, "pip_ready": STATE["pip_ready"]})
        if not self._authed(parsed):
            return self._send_json({"error": "unauthorized (pass ?token=...)"}, 401)

        qs = urllib.parse.parse_qs(parsed.query)
        set_cookie = (qs.get("token") or [""])[0] == ACCESS_TOKEN

        if parsed.path == "/pip.mp4":
            if not PIP_MP4_PATH.exists():
                ensure_pip_mp4()
            if not PIP_MP4_PATH.exists():
                return self._send_json({"error": "pip.mp4 not available"}, 503)
            return self._serve_file_range(PIP_MP4_PATH, download=False, ctype_override="video/mp4")

        if parsed.path in ("/", "/agy"):
            raw = DASHBOARD_HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            if set_cookie:
                self.send_header("Set-Cookie", f"agy_tok={ACCESS_TOKEN}; Path=/; SameSite=Lax")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if parsed.path == "/api/status":
            return self._send_json(build_status())

        if parsed.path == "/files" or parsed.path.startswith("/files/"):
            rel = urllib.parse.unquote(parsed.path[len("/files"):]).lstrip("/")
            target = (WORKSPACE / rel).resolve()
            ws_real = WORKSPACE.resolve()
            if not str(target).startswith(str(ws_real)) or not target.exists():
                return self._send_json({"error": "not found"}, 404)
            if target.is_dir():
                rows = []
                if rel:
                    parent = str(Path(rel).parent)
                    rows.append(f'<li><a href="/files/{"" if parent=="." else parent}">.. (up)</a></li>')
                for item in sorted(target.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
                    sub = urllib.parse.quote(f"{rel}/{item.name}".lstrip("/"))
                    sz = "" if item.is_dir() else f" ({item.stat().st_size/1024:.1f} KB)"
                    dl = "" if item.is_dir() else f' &middot; <a href="/files/{sub}?download=1">download</a>'
                    rows.append(f'<li><a href="/files/{sub}">{html.escape(item.name)}{"/" if item.is_dir() else ""}</a>{sz}{dl}</li>')
                page = f"<!doctype html><html><body style='font-family:system-ui;background:#0f1117;color:#e6edf3;padding:16px'><h2>/workspace/{html.escape(rel)}</h2><a style='color:#58a6ff' href='/agy'>&larr; Dashboard</a><ul>{''.join(rows)}</ul></body></html>".encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)
                return
            self._serve_file_range(target, download=("download" in qs))
            return

        return self._send_json({"error": "not found"}, 404)

    def _serve_file_range(self, path: Path, download=False, ctype_override=None):
        size = path.stat().st_size
        ctype = ctype_override or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        code = HTTPStatus.OK
        if rng and rng.startswith("bytes="):
            m = re.match(r"bytes=(\d+)-(\d*)", rng)
            if m:
                start = int(m.group(1))
                if m.group(2):
                    end = min(int(m.group(2)), size - 1)
                code = HTTPStatus.PARTIAL_CONTENT
        length = max(0, end - start + 1)
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(length))
        if code == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            rem = length
            while rem > 0:
                chunk = f.read(min(65536, rem))
                if not chunk:
                    break
                self.wfile.write(chunk)
                rem -= len(chunk)


class ThreadedServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    print(f"=== AGY Studio Server v{VERSION} ({STATE['mode']}) ===", flush=True)
    print(f"Port      : {PORT}", flush=True)
    print(f"Workspace : {WORKSPACE} (Drive mounted: {DRIVE_MOUNTED})", flush=True)
    print(f"Cache Dir : {CACHE_DIR}", flush=True)
    print(f"Local Tmp : {LOCAL_TMP} (Playwright: {PLAYWRIGHT_DIR})", flush=True)
    print(f"Local URL : http://127.0.0.1:{PORT}/agy?token={ACCESS_TOKEN}", flush=True)
    ensure_pip_mp4()
    threading.Thread(target=bootstrap_worker, daemon=True).start()
    start_tunnel_supervisor()
    with ThreadedServer(("0.0.0.0", PORT), Handler) as srv:
        srv.serve_forever()


if __name__ == "__main__":
    main()
