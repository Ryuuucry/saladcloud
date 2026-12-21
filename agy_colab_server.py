#!/usr/bin/env python3
"""
agy_colab_server.py (v1.2.0) — Google Colab T4 & SaladCloud Unified Workspace Server
- Symlinks /workspace -> Google Drive on Colab for persistent projects & auth backups
- Installs & caches Blender 5.2.6 LTS, Google Antigravity CLI (agy), and animation skills
- Runs agy remote-control daemon + mobile /agy dashboard + HTTP-Range /files media server
- Auto-detects GPU VRAM, NVIDIA driver (>=575 OptiX vs CUDA), and EGL/WSL2 status
- Optional Cloudflare Tunnel supervisor (off by default on Colab Free)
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

VERSION = "1.2.0"
PORT = int(os.environ.get("PORT", "8080"))
IS_COLAB = os.path.exists("/content") or "COLAB_RELEASE_TAG" in os.environ
DRIVE_ROOT = Path("/content/drive/MyDrive")
DRIVE_MOUNTED = DRIVE_ROOT.exists()

# Persistent workspace: symlink /workspace -> Drive on Colab so existing prompts work unchanged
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

HOME = Path.home()
os.environ["PATH"] = f"{HOME / '.local/bin'}:/usr/local/bin:{os.environ.get('PATH', '')}"

ACCESS_TOKEN = os.environ.get("ACCESS_TOKEN") or base64.urlsafe_b64encode(os.urandom(18)).decode().rstrip("=")
AGY_DEVICE_NAME = os.environ.get("AGY_DEVICE_NAME", "colab-t4" if IS_COLAB else "salad-gpu")
BLENDER_VER = os.environ.get("BLENDER_VER", "5.2.6")
INSTALL_BLENDER = os.environ.get("INSTALL_BLENDER", "1") == "1"
INSTALL_ANIMATION_SKILLS = os.environ.get("INSTALL_ANIMATION_SKILLS", "1") == "1"
INSTALL_RICKS_CLIP = os.environ.get("INSTALL_RICKS_CLIP", "1") == "1"
INSTALL_CARTOON_KIT = os.environ.get("INSTALL_CARTOON_KIT", "1") == "1"
# Default OFF on Colab Free (tunneled web UIs require Colab Compute Units / paid balance)
ENABLE_TUNNEL = os.environ.get("ENABLE_CLOUDFLARE_TUNNEL", "0" if IS_COLAB else "1") == "1"

STATE = {
    "version": VERSION,
    "mode": "colab" if IS_COLAB else "linux",
    "drive_mounted": DRIVE_MOUNTED,
    "setup_step": "initializing",
    "setup_done": False,
    "tunnel_url": None,
    "oauth_url": None,
    "oauth_log": "",
    "last_error": None,
}
STATE_LOCK = threading.Lock()


def run_cmd(cmd, timeout=120, cwd=None):
    try:
        p = subprocess.run(
            cmd,
            shell=isinstance(cmd, str),
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )
        return p.returncode, p.stdout.strip()
    except Exception as e:
        return -1, str(e)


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
            # Blender 5.2+ OptiX requires driver >= 575 and Turing/RTX+ (T4, L4, RTX 20/30/40/50)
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
    return {
        "free_gb": round(st.free / (1024 ** 3), 2),
        "total_gb": round(st.total / (1024 ** 3), 2),
    }


def download_file(url, dest: Path):
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/128.0 Safari/537.36"},
    )
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1024 * 1024)
    tmp.replace(dest)


def install_blender():
    if shutil.which("blender"):
        return
    with STATE_LOCK:
        STATE["setup_step"] = f"installing Blender {BLENDER_VER} LTS"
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
                print(f"[setup] Downloading {u} -> {cached_tar}")
                download_file(u, cached_tar)
                last_err = None
                break
            except Exception as e:
                last_err = e
                print(f"[setup] Mirror failed ({u}): {e}")
        if last_err:
            with STATE_LOCK:
                STATE["last_error"] = f"Blender download failed: {last_err}"
            return
    opt_dir = Path("/opt") / f"blender-{BLENDER_VER}-linux-x64"
    if not (opt_dir / "blender").exists():
        print(f"[setup] Extracting {cached_tar} -> /opt/")
        rc, out = run_cmd(f"tar -xf '{cached_tar}' -C /opt", timeout=300)
        if rc != 0:
            with STATE_LOCK:
                STATE["last_error"] = f"Blender extract failed: {out[-300:]}"
            return
    link = Path("/usr/local/bin/blender")
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(opt_dir / "blender")
    print("[setup] Blender ready:", run_cmd("blender --version")[1].splitlines()[0])


def install_agy():
    if shutil.which("agy"):
        return
    with STATE_LOCK:
        STATE["setup_step"] = "installing Antigravity CLI (agy)"
    rc, out = run_cmd("curl -fsSL https://antigravity.google/cli/install.sh | bash", timeout=180)
    if rc != 0:
        with STATE_LOCK:
            STATE["last_error"] = f"agy install failed: {out[-300:]}"


def restore_auth_from_cache():
    backup = CACHE_DIR / "agy_auth_backup.tar.gz"
    if backup.exists() and not (HOME / ".gemini").exists():
        try:
            with tarfile.open(backup, "r:gz") as tf:
                tf.extractall(HOME)
            print(f"[auth] Restored ~/.gemini from {backup}")
            return True
        except Exception as e:
            print(f"[auth] Restore failed: {e}")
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


def install_skills():
    repos = []
    if INSTALL_ANIMATION_SKILLS:
        repos.append(("https://github.com/artemnovitckii/claude-animation-skills.git", WORKSPACE / "claude-animation-skills"))
    if INSTALL_RICKS_CLIP:
        repos.append(("https://github.com/JosuaZxz/ricks-clip-skill.git", WORKSPACE / "ricks-clip-skill"))
    for url, dst in repos:
        if not dst.exists():
            with STATE_LOCK:
                STATE["setup_step"] = f"cloning {dst.name}"
            rc, out = run_cmd(f"git clone --depth 1 '{url}' '{dst}'", timeout=180)
            if rc != 0:
                print(f"[setup] Clone warning for {dst.name}: {out[-200:]}")
    if INSTALL_CARTOON_KIT:
        kit_dir = WORKSPACE / "cartoon-kit"
        zip_candidates = [CACHE_DIR / "Cartoon_Shorts_Skill.zip", WORKSPACE / "Cartoon_Shorts_Skill.zip"]
        if not kit_dir.exists():
            for z in zip_candidates:
                if z.exists():
                    with STATE_LOCK:
                        STATE["setup_step"] = "extracting Cartoon_Shorts_Skill.zip"
                    kit_dir.mkdir(parents=True, exist_ok=True)
                    run_cmd(f"unzip -qo '{z}' -d '{kit_dir}'", timeout=180)
                    break


def agy_daemon_status():
    if not shutil.which("agy"):
        return {"installed": False, "running": False, "raw": "agy not installed"}
    rc, out = run_cmd("agy remote-control status", timeout=15)
    running = rc == 0 and ("running" in out.lower() or "connected" in out.lower() or "active" in out.lower())
    return {"installed": True, "running": running, "raw": out}


def agy_start_daemon():
    if not shutil.which("agy"):
        return False, "agy not installed"
    env = os.environ.copy()
    env["AGY_DEVICE_NAME"] = AGY_DEVICE_NAME
    p = subprocess.run(
        ["agy", "remote-control", "start"],
        cwd=str(WORKSPACE),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=30,
    )
    return p.returncode == 0, p.stdout.strip()


def agy_stop_daemon():
    if not shutil.which("agy"):
        return False, "agy not installed"
    rc, out = run_cmd("agy remote-control stop", timeout=15)
    return rc == 0, out


def start_pty_login():
    """Runs agy in a PTY to surface the Google OAuth URL for headless sign-in."""
    def _worker():
        with STATE_LOCK:
            STATE["oauth_url"] = None
            STATE["oauth_log"] = "Starting agy login PTY...\n"
        master, slave = pty.openpty()
        proc = subprocess.Popen(
            ["agy", "--remote-control"],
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
                with STATE_LOCK:
                    STATE["last_error"] = f"cloudflared download failed: {e}"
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
                    print(f"[tunnel] Public URL: {m.group(0)}/agy?token={ACCESS_TOKEN}")
            proc.wait()
            time.sleep(5)

    threading.Thread(target=_run, daemon=True).start()


def bootstrap_worker():
    try:
        restore_auth_from_cache()
        install_agy()
        if INSTALL_BLENDER:
            install_blender()
        install_skills()
        if (HOME / ".gemini").exists():
            with STATE_LOCK:
                STATE["setup_step"] = "starting agy remote-control"
            ok, msg = agy_start_daemon()
            print(f"[agy] daemon start ({ok}): {msg}")
        with STATE_LOCK:
            STATE["setup_step"] = "ready"
            STATE["setup_done"] = True
        print("[setup] Bootstrap complete.")
    except Exception as e:
        with STATE_LOCK:
            STATE["last_error"] = str(e)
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
        "gpu": gpu_info(),
        "disk": disk_info(),
        "blender": bl_out.splitlines()[0] if bl_rc == 0 and bl_out else "not installed",
        "fish_key_configured": bool(os.environ.get("FISH_API_KEY")),
        "skills": {
            "claude_animation_skills": (WORKSPACE / "claude-animation-skills").exists(),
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
button.sec,a.sec{background:#30363d} pre{background:#0d1117;padding:10px;border-radius:8px;overflow:auto;font-size:11px;max-height:180px}
</style></head><body>
<div class="card"><h1>AGY Studio (v1.2.0 — Colab T4 / Linux)</h1>
<div id="status">Loading...</div>
<div style="margin-top:10px">
  <button onclick="act('/api/agy/start')">Start Remote Control</button>
  <button class="sec" onclick="act('/api/agy/stop')">Stop</button>
  <button class="sec" onclick="act('/api/agy/login')">Sign In (OAuth PTY)</button>
  <button class="sec" onclick="act('/api/auth/backup')">Backup Auth to Drive</button>
  <a class="btn sec" id="filesLink" href="/files">Browse /files</a>
</div></div>
<div class="card" id="oauthBox" style="display:none"><b>Google OAuth Sign-In URL:</b><div id="oauthUrl" style="margin-top:6px;word-break:break-all"></div><pre id="oauthLog"></pre></div>
<script>
const tok = new URLSearchParams(location.search).get('token') || '';
document.getElementById('filesLink').href = '/files' + (tok ? '?token=' + encodeURIComponent(tok) : '');
async function act(p){
  const r = await fetch(p + (tok ? '?token='+encodeURIComponent(tok) : ''), {method:'POST'});
  alert(await r.text()); load();
}
async function load(){
  const r = await fetch('/api/status' + (tok ? '?token='+encodeURIComponent(tok) : ''));
  const d = await r.json();
  const b = (ok,t)=>`<span class="badge ${ok?'ok':'warn'}">${t}</span>`;
  document.getElementById('status').innerHTML = `<div class="grid">
    <div><b>Mode:</b> ${d.mode} (Drive: ${d.drive_mounted?'Mounted':'Local'})</div>
    <div><b>Setup:</b> ${b(d.setup_done, d.setup_step)}</div>
    <div><b>GPU:</b> ${d.gpu.name} (${d.gpu.vram_free_mib}/${d.gpu.vram_total_mib} MiB free)</div>
    <div><b>Driver / Cycles:</b> ${d.gpu.driver_version} &rarr; ${b(true, d.gpu.recommended_cycles)}</div>
    <div><b>GL/EGL:</b> ${d.gpu.egl_mode}</div>
    <div><b>Blender:</b> ${d.blender}</div>
    <div><b>Antigravity:</b> ${b(d.agy.running, d.agy.running?'Connected':'Idle')} (${d.device_name})</div>
    <div><b>Fish Audio Key:</b> ${b(d.fish_key_configured, d.fish_key_configured?'Configured':'Missing')}</div>
    <div><b>Skills:</b> LowPoly:${d.skills.claude_animation_skills?'OK':'--'} | Ricks:${d.skills.ricks_clip_skill?'OK':'--'} | Kit:${d.skills.cartoon_kit?'OK':'--'}</div>
    <div><b>Disk Free:</b> ${d.disk.free_gb} / ${d.disk.total_gb} GB</div>
  </div>`;
  if(d.oauth_url || d.oauth_log){
    document.getElementById('oauthBox').style.display='block';
    document.getElementById('oauthUrl').innerHTML = d.oauth_url ? `<a style="color:#58a6ff" target="_blank" href="${d.oauth_url}">${d.oauth_url}</a>` : 'Waiting for URL...';
    document.getElementById('oauthLog').textContent = d.oauth_log || '';
  }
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
            return self._send_json({"ok": True, "message": "PTY login started; refresh in 3s for OAuth URL"})
        if parsed.path == "/api/auth/backup":
            ok, msg = backup_auth_to_cache()
            return self._send_json({"ok": ok, "message": msg})
        return self._send_json({"error": "not found"}, 404)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/health":
            return self._send_json({"ok": True, "version": VERSION, "mode": STATE["mode"]})
        if not self._authed(parsed):
            return self._send_json({"error": "unauthorized (pass ?token=...)"}, 401)

        qs = urllib.parse.parse_qs(parsed.query)
        set_cookie = (qs.get("token") or [""])[0] == ACCESS_TOKEN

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

    def _serve_file_range(self, path: Path, download=False):
        size = path.stat().st_size
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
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
    print(f"=== AGY Studio Server v{VERSION} ({STATE['mode']}) ===")
    print(f"Workspace : {WORKSPACE} (Drive mounted: {DRIVE_MOUNTED})")
    print(f"Cache Dir : {CACHE_DIR}")
    print(f"Local URL : http://127.0.0.1:{PORT}/agy?token={ACCESS_TOKEN}")
    print(f"Tunnel    : {'ENABLED' if ENABLE_TUNNEL else 'DISABLED (use antigravity.google.com + Google Drive on Colab Free)'}")
    threading.Thread(target=bootstrap_worker, daemon=True).start()
    start_tunnel_supervisor()
    with ThreadedServer(("0.0.0.0", PORT), Handler) as srv:
        srv.serve_forever()


if __name__ == "__main__":
    main()
