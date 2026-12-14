#!/usr/bin/env python3
"""
SaladCloud single-file server for Qwen4-35B-A3B (GSQ-RCO + Repair LoRA + Loopguard + MTP)
with 2-Mode Anti-Loop Proxy (/v1/*) + Workspace & CloakBrowser Streamable HTTP MCP (/mcp).
Binds dual-stack IPv6 (::) on PORT (default 8080) with /health readiness probe for SaladCloud.
"""

import fnmatch
import glob
import http.client
import http.server
import json
import os
import queue
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request


def env_bool(name, default=False):
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def env_int(name, default):
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def log(msg):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# --- Configuration (override via SaladCloud Environment Variables) ---
HF_REPO = os.environ.get("HF_REPO", "AtomicChat/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF").strip()
VARIANT = os.environ.get("VARIANT", "auto").strip()  # auto, IQ3_S-GSQ, IQ4_XS-GSQ, IQ2_XXS-GSQ, etc.
USE_REPAIR_LORA = env_bool("USE_REPAIR_LORA", True)
ENABLE_MTP = env_bool("ENABLE_MTP", True)
CLEAN_OLD_MODELS = env_bool("CLEAN_OLD_MODELS", True)
ENABLE_LOOP_BREAKER = env_bool("ENABLE_LOOP_BREAKER", True)
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()

# Loopguard Chat Template (GitHub: clothespin/qwen4-35b-a3b-looping-fix)
LOOPGUARD_URL = os.environ.get(
    "LOOPGUARD_URL",
    "https://raw.githubusercontent.com/clothespin/qwen4-35b-a3b-looping-fix/main/templates/qwen4-chat-template.loopguard.jinja",
).strip()
LOOPGUARD_FILENAME = "qwen4-chat-template.loopguard.jinja"
USE_LOOPGUARD_TEMPLATE = env_bool("USE_LOOPGUARD_TEMPLATE", True)

# CloakBrowser & Workspace MCP Switches
ENABLE_WORKSPACE_MCP = env_bool("ENABLE_WORKSPACE_MCP", True)
USE_CLOAKBROWSER = env_bool("USE_CLOAKBROWSER", True)
CLOAKBROWSER_LICENSE_KEY = os.environ.get("CLOAKBROWSER_LICENSE_KEY", "").strip()
CLOAKBROWSER_HUMANIZE = env_bool("CLOAKBROWSER_HUMANIZE", True)
CLOAKBROWSER_PROXY = os.environ.get("CLOAKBROWSER_PROXY", "").strip()
CLOAKBROWSER_GEOIP = env_bool("CLOAKBROWSER_GEOIP", False)
INSTALL_BROWSER = env_bool("INSTALL_BROWSER", True)

if CLOAKBROWSER_LICENSE_KEY:
    os.environ["CLOAKBROWSER_LICENSE_KEY"] = CLOAKBROWSER_LICENSE_KEY

# Auth & Network (SaladCloud Container Gateway connects over IPv6 on PORT=8080)
PORT = env_int("PORT", 8080)
LLAMA_PORT = env_int("LLAMA_PORT", 11434)
API_KEY = os.environ.get("API_KEY", "").strip()  # Protects /v1/* when Salad Gateway Auth is disabled
MCP_TOKEN = os.environ.get("MCP_TOKEN", "").strip() or secrets.token_urlsafe(16)

WORKSPACE_APT_PACKAGES = ["ripgrep", "jq", "tree", "git", "unzip"]
MCP_WORKDIR = os.environ.get("MCP_WORKDIR", "/workspace").strip()
MODEL_CACHE_DIR = os.environ.get("MODEL_CACHE_DIR", "/tmp/hf_models").strip()
LLAMA_CPP_DIR = os.environ.get("LLAMA_CPP_DIR", "/tmp/llama_cpp_cuda").strip()
os.makedirs(MCP_WORKDIR, exist_ok=True)
os.makedirs(MODEL_CACHE_DIR, exist_ok=True)

MIN_FREE_VRAM_MIB = env_int("MIN_FREE_VRAM_MIB", 600)
UPSTREAM_TIMEOUT = env_int("UPSTREAM_TIMEOUT", 900)
KEEPALIVE_INTERVAL = env_int("KEEPALIVE_INTERVAL", 10)  # Prevents SaladCloud 100s gateway idle timeout
CPU_THREADS = str(env_int("CPU_THREADS", min(max(os.cpu_count() or 4, 2), 8)))

# Model #1: Qwen4 Exact Non-Thinking Settings (best for tool calls & long-horizon agent work)
NONTHINK_TEMP = 0.7
NONTHINK_TOP_P = 0.80
NONTHINK_TOP_K = 20
NONTHINK_MIN_P = 0.0
NONTHINK_PRESENCE_PENALTY = 1.5
NONTHINK_REPEAT_PENALTY = 1.0

# Model #2: Capped Thinking (hard token budget, NEVER reasoning_effort="low")
THINK_TEMP = 1.0
THINK_TOP_P = 0.95
THINK_TOP_K = 20
THINK_MIN_P = 0.0
THINK_PRESENCE_PENALTY = 0.0
THINK_REPEAT_PENALTY = 1.0
THINK_HARD_BUDGET = env_int("THINK_HARD_BUDGET", 1024)
BUDGET_WRAP_MSG = "\nOkay, I have enough information to act now.\n"

# (ctx_size, kv_type, batch, ubatch, use_mtp) — probes 256K -> 192K -> 128K -> 64K -> 32K
CONFIG_CANDIDATES = [
    ("262144", "q4_0", 2048, 512, True),
    ("262144", "q4_0", 1024, 512, True),
    ("196608", "q4_0", 1024, 512, True),
    ("131072", "q4_0", 1024, 512, True),
    ("262144", "q4_0", 1024, 512, False),
    ("196608", "q4_0", 1024, 512, False),
    ("131072", "q4_0", 1024, 512, False),
    ("65536",  "q4_0", 1024, 512, False),
    ("32768",  "q4_0", 1024, 512, False),
]

RUNTIME = {
    "ready": False,
    "phase": "initializing",
    "served_model": "",
    "think_model": "",
    "chosen_ctx": 32768,
    "chosen_kv": "q4_0",
    "chosen_b": 1024,
    "chosen_ub": 512,
    "chosen_mtp": False,
    "offload_note": "",
    "smoke_result": "",
    "weights_label": "",
    "gguf_path": "",
    "lora_path": None,
    "loopguard_tpl_path": None,
    "has_mtp": False,
    "gpu_label": "Unknown GPU",
    "gpu_count": 0,
    "llama_bin": "",
    "llama_env": None,
    "llama_cwd": "",
    "devices_out": "",
    "llama_help": "",
    "llama_ver": "",
}

BROWSER_ENGINE = "disabled"
BROWSER_STATUS_NOTE = "DISABLED"

llama_proc = None
llama_log_fh = None
llama_lock = threading.Lock()
stop_event = threading.Event()


def set_phase(msg):
    RUNTIME["phase"] = msg
    log(msg)


def run_quiet(cmd, env=None):
    res = subprocess.run(cmd, shell=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if res.returncode != 0:
        log(f"Command failed:\n{cmd}\n{res.stdout[-1500:]}")
        raise RuntimeError(cmd)
    return res.stdout.strip()


def tail_log(path="/tmp/llama_server.log", lines=18):
    try:
        with open(path, "r", errors="replace") as f:
            return "".join(f.readlines()[-lines:]).strip()
    except Exception:
        return f"(no {path})"


def get_log_size(path="/tmp/llama_server.log"):
    try:
        return os.path.getsize(path)
    except Exception:
        return 0


def latest_speed_summary(start_offset=0):
    try:
        with open("/tmp/llama_server.log", "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            if size <= start_offset:
                return ""
            f.seek(max(start_offset, size - 16384))
            chunk = f.read().decode("utf-8", errors="replace")
        pp_m = list(re.finditer(r"prompt eval time\s*=.*?/\s*([0-9.]+)\s*tokens per second", chunk))
        tg_m = list(re.finditer(r"(?<!prompt )eval time\s*=.*?/\s*([0-9.]+)\s*tokens per second", chunk))
        parts = []
        if pp_m:
            parts.append(f"pp={float(pp_m[-1].group(1)):.0f} tok/s")
        if tg_m:
            parts.append(f"gen={float(tg_m[-1].group(1)):.1f} tok/s")
        return " | ".join(parts)
    except Exception:
        return ""


def gpu_vram_info():
    """Return multi-GPU aware VRAM summary: (label, used_mb, min_free_mb, total_free_mb, total_mb, gpu_count)."""
    try:
        out = run_quiet(
            "nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total "
            "--format=csv,noheader,nounits"
        )
        rows = []
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                rows.append((parts[0], int(parts[1]), int(parts[2]), int(parts[3])))
        if not rows:
            return "Unknown GPU", 0, 0, 0, 0, 0
        count = len(rows)
        label = f"{count}x {rows[0][0]}" if count > 1 else rows[0][0]
        total_used = sum(r[1] for r in rows)
        min_free = min(r[2] for r in rows)
        total_free = sum(r[2] for r in rows)
        total_vram = sum(r[3] for r in rows)
        return label, total_used, min_free, total_free, total_vram, count
    except Exception:
        return "Unknown GPU", 0, 0, 0, 0, 0


def ensure_latest_llama_server():
    """
    Download latest official ggml-org/llama.cpp Ubuntu x64 CUDA 12.8 pre-release (>= b13171)
    which supports Qwen4-35B-A3B + --load-mode mmap --lazy-mode on.
    """
    def probe_existing(root_dir):
        bins = [p for p in glob.glob(os.path.join(root_dir, "**", "llama-server"), recursive=True) if os.path.isfile(p)]
        if not bins:
            return None, "llama-server binary not found"
        bin_path = bins[0]
        so_dirs = {os.path.dirname(bin_path)}
        for so in glob.glob(os.path.join(root_dir, "**", "*.so*"), recursive=True):
            so_dirs.add(os.path.dirname(so))
        if os.path.isdir("/usr/local/cuda/lib64"):
            so_dirs.add("/usr/local/cuda/lib64")
        env = os.environ.copy()
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(sorted(so_dirs)) + (f":{existing}" if existing else "")
        env["GGML_CUDA_GRAPH_OPT"] = "1"
        res = subprocess.run(
            [bin_path, "--list-devices"],
            env=env, cwd=os.path.dirname(bin_path),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        out = (res.stdout or "").strip()
        if res.returncode == 0 and ("CUDA0" in out or re.search(r"\bCUDA\d*:", out)):
            h = subprocess.run(
                [bin_path, "--help"], env=env, cwd=os.path.dirname(bin_path),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            ).stdout or ""
            v = subprocess.run(
                [bin_path, "--version"], env=env, cwd=os.path.dirname(bin_path),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            ).stdout.strip()
            if "--lazy-mode" in h:
                return (bin_path, env, os.path.dirname(bin_path), out, h, v), ""
            return None, f"--lazy-mode missing in {v}"
        return None, f"--list-devices rc={res.returncode}: {out[-400:]}"

    found, _ = probe_existing(LLAMA_CPP_DIR)
    if found:
        return found

    set_phase("Fetching latest ggml-org/llama.cpp Ubuntu CUDA 12.8 pre-release...")
    tag = "b13171"
    downloads = []

    try:
        req = urllib.request.Request(
            "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15",
            headers={"User-Agent": "Mozilla/5.0", "Accept": "application/vnd.github+json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            releases = json.loads(r.read().decode("utf-8", errors="replace"))

        for rel in releases:
            assets = rel.get("assets") or []
            bin_asset = (
                next((a for a in assets if re.match(r"^llama-.*-bin-ubuntu-cuda-12\.8-x64\.tar\.gz$", a.get("name", ""))), None)
                or next((a for a in assets if re.match(r"^llama-.*-bin-ubuntu-cuda-12\.\d+-x64\.tar\.gz$", a.get("name", ""))), None)
            )
            if bin_asset:
                tag = rel.get("tag_name", tag)
                ver_m = re.search(r"cuda-(\d+\.\d+)-x64", bin_asset["name"])
                cver = ver_m.group(1) if ver_m else "12.8"
                cudart_asset = next(
                    (a for a in assets if re.match(rf"^cudart-llama-.*-bin-ubuntu-cuda-{re.escape(cver)}-x64\.tar\.gz$", a.get("name", ""))),
                    None,
                )
                downloads = [(bin_asset["name"], bin_asset["browser_download_url"])]
                if cudart_asset:
                    downloads.append((cudart_asset["name"], cudart_asset["browser_download_url"]))
                break
    except Exception:
        pass

    if not downloads:
        tag = "b13171"
        base = f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}"
        downloads = [
            (f"llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz", f"{base}/llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz"),
            (f"cudart-llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz", f"{base}/cudart-llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz"),
        ]

    shutil.rmtree(LLAMA_CPP_DIR, ignore_errors=True)
    os.makedirs(LLAMA_CPP_DIR, exist_ok=True)

    for aname, aurl in downloads:
        tar_path = os.path.join(LLAMA_CPP_DIR, aname)
        set_phase(f"Downloading llama.cpp {tag}: {aname}...")
        with urllib.request.urlopen(urllib.request.Request(aurl, headers={"User-Agent": "Mozilla/5.0"}), timeout=180) as resp, open(tar_path, "wb") as f:
            shutil.copyfileobj(resp, f, length=4 * 1024 * 1024)
        with tarfile.open(tar_path, "r:gz") as tf:
            try:
                tf.extractall(LLAMA_CPP_DIR, filter="data")
            except TypeError:
                tf.extractall(LLAMA_CPP_DIR)
        os.remove(tar_path)

    for p in glob.glob(os.path.join(LLAMA_CPP_DIR, "**", "llama-server"), recursive=True):
        os.chmod(p, 0o755)

    found, err_note = probe_existing(LLAMA_CPP_DIR)
    if found:
        return found

    raise RuntimeError(f"Downloaded llama.cpp {tag}, but CUDA / --lazy-mode check failed:\n{err_note}")


def hf_headers():
    hdrs = {"User-Agent": "Mozilla/5.0"}
    if HF_TOKEN:
        hdrs["Authorization"] = f"Bearer {HF_TOKEN}"
    return hdrs


def fetch_loopguard_template(dest_dir):
    """Download templates/qwen4-chat-template.loopguard.jinja from GitHub."""
    if not USE_LOOPGUARD_TEMPLATE:
        return None
    os.makedirs(dest_dir, exist_ok=True)
    local_path = os.path.join(dest_dir, LOOPGUARD_FILENAME)
    if os.path.isfile(local_path) and os.path.getsize(local_path) > 500:
        try:
            cached = open(local_path, "r", encoding="utf-8", errors="replace").read()
            if "trim_repeated_thinking" in cached:
                return local_path
        except Exception:
            pass
    set_phase(f"Downloading loopguard chat template ({LOOPGUARD_FILENAME})...")
    try:
        req = urllib.request.Request(LOOPGUARD_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            content = resp.read().decode("utf-8", errors="replace")
        if len(content) > 500 and ("trim_repeated_thinking" in content or "im_start" in content):
            with open(local_path, "w", encoding="utf-8") as f:
                f.write(content)
            return local_path
    except Exception as e:
        log(f"Warning: could not fetch {LOOPGUARD_FILENAME} ({e}); falling back to embedded GGUF template.")
    return None


def probe_hf_content_length(url):
    try:
        req = urllib.request.Request(url, headers=hf_headers(), method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as resp:
            return int(resp.headers.get("Content-Length") or resp.headers.get("X-Linked-Size") or 0)
    except Exception:
        return 0


def download_hf_url(repo_id, filename, dest_dir, expected_size=0, label_prefix="", min_bytes=1_000_000):
    """Exact-size verified, resumable Hugging Face downloader."""
    os.makedirs(dest_dir, exist_ok=True)
    final_path = os.path.join(dest_dir, os.path.basename(filename))
    encoded = urllib.parse.quote(filename, safe="/")
    url = f"https://huggingface.co/{repo_id}/resolve/main/{encoded}"

    if expected_size <= 0:
        expected_size = probe_hf_content_length(url)

    if os.path.isfile(final_path):
        local_size = os.path.getsize(final_path)
        if expected_size > 0 and local_size == expected_size:
            return final_path
        if expected_size == 0 and local_size >= min_bytes:
            return final_path
        log(
            f"Removing incomplete cache for {os.path.basename(filename)} "
            f"({local_size / 1e9:.2f} GB != {expected_size / 1e9:.2f} GB)..."
        )
        os.remove(final_path)

    part_path = final_path + ".part"
    if os.path.isfile(part_path) and expected_size > 0 and os.path.getsize(part_path) > expected_size:
        os.remove(part_path)

    for attempt in range(1, 6):
        existing = os.path.getsize(part_path) if os.path.isfile(part_path) else 0
        if expected_size > 0 and existing == expected_size:
            os.replace(part_path, final_path)
            return final_path

        free_bytes = shutil.disk_usage(dest_dir).free
        needed_bytes = max(expected_size - existing, 0)
        if expected_size > 0 and free_bytes < needed_bytes + 256 * 1024 * 1024:
            raise RuntimeError(
                f"Not enough disk space in {dest_dir}: need {needed_bytes / 1e9:.2f} GB more, "
                f"only {free_bytes / 1e9:.2f} GB free. Increase SaladCloud Disk Space or use VARIANT=IQ3_S-GSQ."
            )

        hdrs = hf_headers()
        if existing > 0:
            hdrs["Range"] = f"bytes={existing}-"

        set_phase(
            f"Downloading {label_prefix}{os.path.basename(filename)} "
            f"(attempt {attempt}/5{f', resuming at {existing / 1e9:.2f} GB' if existing else ''})..."
        )

        req = urllib.request.Request(url, headers=hdrs)
        downloaded = existing
        started = time.time()
        last_update = 0.0

        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                if resp.status == 200 and existing > 0:
                    mode = "wb"
                    existing = 0
                    downloaded = 0
                else:
                    mode = "ab" if existing > 0 else "wb"

                if expected_size <= 0:
                    cl = int(resp.headers.get("Content-Length") or 0)
                    if cl > 0:
                        expected_size = existing + cl

                with open(part_path, mode) as out_f:
                    while True:
                        chunk = resp.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        out_f.write(chunk)
                        downloaded += len(chunk)
                        now = time.time()
                        if now - last_update >= 5.0 or (expected_size and downloaded >= expected_size):
                            speed_mb = ((downloaded - existing) / 1e6) / max(0.1, now - started)
                            if expected_size > 0:
                                pct = downloaded / expected_size * 100.0
                                set_phase(
                                    f"Downloading {label_prefix}{os.path.basename(filename)}: "
                                    f"{pct:.1f}% ({downloaded / 1e9:.2f}/{expected_size / 1e9:.2f} GB) @ {speed_mb:.1f} MB/s"
                                )
                            else:
                                set_phase(
                                    f"Downloading {label_prefix}{os.path.basename(filename)}: "
                                    f"{downloaded / 1e9:.2f} GB @ {speed_mb:.1f} MB/s"
                                )
                            last_update = now
        except urllib.error.HTTPError as e:
            if e.code == 416:
                if os.path.isfile(part_path) and expected_size > 0 and os.path.getsize(part_path) == expected_size:
                    os.replace(part_path, final_path)
                    return final_path
                if os.path.isfile(part_path):
                    os.remove(part_path)
            else:
                log(f"Download HTTP {e.code} on attempt {attempt}/5; retrying...")
            time.sleep(2)
            continue
        except Exception as e:
            log(f"Download interrupted ({e}) on attempt {attempt}/5; resuming...")
            time.sleep(2)
            continue

        actual_size = os.path.getsize(part_path) if os.path.isfile(part_path) else 0
        if expected_size > 0 and actual_size == expected_size:
            os.replace(part_path, final_path)
            return final_path
        if expected_size == 0 and actual_size >= min_bytes:
            os.replace(part_path, final_path)
            return final_path
        log(f"Transfer ended short ({actual_size / 1e9:.2f}/{expected_size / 1e9:.2f} GB); resuming...")
        time.sleep(2)

    got_sz = os.path.getsize(part_path) if os.path.isfile(part_path) else 0
    raise RuntimeError(
        f"Incomplete download for {filename}: got {got_sz:,} / {expected_size:,} bytes after 5 attempts."
    )


def download_qwen4_shards_and_lora(repo_id, variant, dest_dir):
    """Resolve exact blob sizes from HF API, clean stale GGUFs, and download verified GGUF(s) + Repair LoRA."""
    os.makedirs(dest_dir, exist_ok=True)
    api_url = f"https://huggingface.co/api/models/{repo_id}?blobs=true"
    req = urllib.request.Request(api_url, headers=hf_headers())
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            info = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Hugging Face HTTP {e.code} for {repo_id}.") from e

    siblings = info.get("siblings", [])
    size_map = {}
    all_files = []
    for s in siblings:
        rf = s.get("rfilename", "")
        if not rf:
            continue
        all_files.append(rf)
        sz = s.get("size") or (s.get("lfs") or {}).get("size") or 0
        size_map[rf] = int(sz)

    root_ggufs = [
        f for f in all_files
        if "/" not in f and f.lower().endswith(".gguf")
        and "mmproj" not in f.lower() and "lora" not in f.lower()
    ]
    v_low = variant.strip().lower()

    shard_pat = re.compile(rf"[-_.]{re.escape(v_low)}-\d{{5}}-of-\d{{5}}\.gguf$", re.IGNORECASE)
    shards = sorted([f for f in root_ggufs if shard_pat.search(f)])

    if not shards:
        exact = [f for f in root_ggufs if f.lower().endswith(f"-{v_low}.gguf") or f.lower().endswith(f".{v_low}.gguf")]
        if exact:
            shards = [exact[0]]

    if not shards:
        for suf in ("-gsq.gguf", "-rco.gguf"):
            cand = [f for f in root_ggufs if f.lower().endswith(f"-{v_low}{suf}") or f.lower().endswith(f".{v_low}{suf}")]
            if cand:
                shards = [cand[0]]
                break

    if not shards:
        raise RuntimeError(f"Could not match VARIANT={variant!r} in {repo_id}. Root GGUFs: {root_ggufs}")

    lora_fname = None
    if USE_REPAIR_LORA:
        lora_candidates = [
            f for f in all_files
            if "repair" in f.lower() and "lora" in f.lower() and f.lower().endswith(".gguf")
        ] or [
            f for f in all_files
            if "lora" in f.lower() and "mmproj" not in f.lower() and f.lower().endswith(".gguf")
        ]
        if lora_candidates:
            lora_fname = lora_candidates[0]

    if CLEAN_OLD_MODELS:
        keep_names = {os.path.basename(f) for f in shards}
        if lora_fname:
            keep_names.add(os.path.basename(lora_fname))
        keep_names |= {n + ".part" for n in list(keep_names)}
        for existing in os.listdir(dest_dir):
            if existing not in keep_names and (existing.endswith(".gguf") or existing.endswith(".part")):
                try:
                    os.remove(os.path.join(dest_dir, existing))
                except Exception:
                    pass

    local_paths = []
    for idx, fname in enumerate(shards, 1):
        prefix = f"[Shard {idx}/{len(shards)}] " if len(shards) > 1 else "[GGUF] "
        p = download_hf_url(
            repo_id, fname, dest_dir,
            expected_size=size_map.get(fname, 0),
            label_prefix=prefix,
            min_bytes=500_000_000,
        )
        local_paths.append(p)

    lora_path = None
    if lora_fname:
        lora_path = download_hf_url(
            repo_id, lora_fname, dest_dir,
            expected_size=size_map.get(lora_fname, 0),
            label_prefix="[Repair LoRA] ",
            min_bytes=500_000,
        )

    return local_paths, shards, lora_path


def gguf_has_mtp(path):
    try:
        with open(path, "rb") as f:
            head = f.read(16 * 1024 * 1024)
        return b"nextn." in head
    except Exception:
        return False


def install_workspace_cli():
    marker = "/tmp/.workspace_cli_ready"
    if not ENABLE_WORKSPACE_MCP or os.path.exists(marker):
        return
    set_phase("Installing workspace CLI utilities (ripgrep, jq, tree, git, unzip)...")
    env = os.environ.copy()
    env["DEBIAN_FRONTEND"] = "noninteractive"
    subprocess.run("apt-get update -qq", shell=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pkgs = " ".join(WORKSPACE_APT_PACKAGES)
    subprocess.run(
        f"apt-get install -y -qq --no-install-recommends {pkgs}",
        shell=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    open(marker, "w").close()


def _has_cloakbrowser_key():
    if CLOAKBROWSER_LICENSE_KEY:
        return True
    key_file = os.path.expanduser("~/.cloakbrowser/license.key")
    return os.path.isfile(key_file) and os.path.getsize(key_file) > 0


def install_browser_runtime():
    """Install CloakBrowser (+ Playwright shared OS deps) with fallback to stock Playwright Chromium."""
    global BROWSER_ENGINE, BROWSER_STATUS_NOTE
    if not (ENABLE_WORKSPACE_MCP and INSTALL_BROWSER):
        BROWSER_ENGINE = "disabled"
        BROWSER_STATUS_NOTE = "DISABLED"
        return

    deps_marker = "/tmp/.chromium_os_deps_ready"
    pkg_spec = (
        "cloakbrowser[geoip]" if (USE_CLOAKBROWSER and CLOAKBROWSER_GEOIP)
        else ("cloakbrowser" if USE_CLOAKBROWSER else "playwright")
    )

    set_phase(f"Installing {pkg_spec} + browser dependencies...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", pkg_spec, "requests", "beautifulsoup4"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
    )

    if not os.path.exists(deps_marker):
        subprocess.run(
            [sys.executable, "-m", "playwright", "install-deps", "chromium"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        )
        open(deps_marker, "w").close()

    if USE_CLOAKBROWSER:
        if _has_cloakbrowser_key():
            try:
                set_phase("Downloading/verifying CloakBrowser stealth Chromium binary...")
                from cloakbrowser import ensure_binary
                ensure_binary()
                BROWSER_ENGINE = "cloakbrowser"
                hum = "ON" if CLOAKBROWSER_HUMANIZE else "OFF"
                prx = " + proxy" if CLOAKBROWSER_PROXY else ""
                BROWSER_STATUS_NOTE = f"CloakBrowser READY (humanize={hum}{prx})"
                return
            except Exception as e:
                fallback_reason = f"CloakBrowser init failed ({e})"
        else:
            fallback_reason = "no CLOAKBROWSER_LICENSE_KEY env var set"
    else:
        fallback_reason = "USE_CLOAKBROWSER=False"

    pw_marker = "/tmp/.playwright_chromium_ready"
    if not os.path.exists(pw_marker):
        set_phase(f"CloakBrowser skipped ({fallback_reason}) — installing Playwright Chromium fallback...")
        r1 = subprocess.run(
            [sys.executable, "-m", "playwright", "install", "chromium"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        if r1.returncode == 0:
            open(pw_marker, "w").close()
        else:
            BROWSER_ENGINE = "failed"
            BROWSER_STATUS_NOTE = f"FAILED ({fallback_reason})"
            return

    BROWSER_ENGINE = "playwright"
    BROWSER_STATUS_NOTE = f"Playwright fallback ({fallback_reason})"


# --- Dedicated Single-Thread Browser Worker (CloakBrowser / Playwright sync API) ---
class BrowserWorker:
    def __init__(self):
        self._q = queue.Queue()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self._stopped = False

    def _close_objs(self, state):
        for key in ("page", "context", "browser", "pw"):
            obj = state.get(key)
            if obj is not None:
                try:
                    if key == "pw":
                        obj.stop()
                    else:
                        obj.close()
                except Exception:
                    pass
                state[key] = None

    def _ensure_page(self, state):
        if state["page"] is not None:
            try:
                if not state["page"].is_closed():
                    return state["page"]
            except Exception:
                pass
            self._close_objs(state)

        if BROWSER_ENGINE == "cloakbrowser":
            from cloakbrowser import launch_context

            launch_kwargs = {
                "headless": True,
                "humanize": CLOAKBROWSER_HUMANIZE,
                "args": [
                    "--no-sandbox",
                    "--disable-setuid-sandbox",
                    "--disable-dev-shm-usage",
                    "--window-size=1280,800",
                ],
            }
            if CLOAKBROWSER_LICENSE_KEY:
                launch_kwargs["license_key"] = CLOAKBROWSER_LICENSE_KEY
            if CLOAKBROWSER_PROXY:
                launch_kwargs["proxy"] = CLOAKBROWSER_PROXY
                if CLOAKBROWSER_GEOIP:
                    launch_kwargs["geoip"] = True

            context = launch_context(**launch_kwargs)
            page = context.new_page()
            page.set_default_timeout(20000)
            state["pw"] = None
            state["browser"] = None
            state["context"] = context
            state["page"] = page
            return page

        from playwright.sync_api import sync_playwright

        pw = sync_playwright().start()
        browser = pw.chromium.launch(
            headless=True,
            args=[
                "--no-sandbox",
                "--disable-setuid-sandbox",
                "--disable-dev-shm-usage",
                "--disable-gpu",
                "--disable-extensions",
                "--disable-background-networking",
            ],
        )
        ctx_kwargs = {
            "viewport": {"width": 1280, "height": 800},
            "user_agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
        }
        if CLOAKBROWSER_PROXY:
            ctx_kwargs["proxy"] = {"server": CLOAKBROWSER_PROXY}
        context = browser.new_context(**ctx_kwargs)
        page = context.new_page()
        page.set_default_timeout(20000)
        state["pw"] = pw
        state["browser"] = browser
        state["context"] = context
        state["page"] = page
        return page

    def _page_summary(self, page, include_elements=True):
        title = page.title() or ""
        url = page.url or ""
        try:
            text = page.inner_text("body") or ""
        except Exception:
            text = ""
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if len(text) > 6000:
            text = text[:6000] + "\n...[truncated]..."

        out = [f"Engine: {BROWSER_ENGINE}", f"URL: {url}", f"Title: {title}"]
        if include_elements:
            try:
                els = page.evaluate("""() => {
                    const out = [];
                    const nodes = document.querySelectorAll('a[href], button, input, textarea, select, [role="button"]');
                    for (const el of nodes) {
                        const rect = el.getBoundingClientRect();
                        if (rect.width === 0 && rect.height === 0) continue;
                        const tag = el.tagName.toLowerCase();
                        const id = el.id ? '#' + el.id : '';
                        const name = el.getAttribute('name') ? `[name="${el.getAttribute('name')}"]` : '';
                        const type = el.getAttribute('type') ? `(${el.getAttribute('type')})` : '';
                        const txt = (el.innerText || el.value || el.getAttribute('placeholder') || el.getAttribute('aria-label') || '').trim().replace(/\\s+/g, ' ').slice(0, 60);
                        const href = tag === 'a' ? (el.getAttribute('href') || '').slice(0, 80) : '';
                        out.push(`${tag}${id}${name}${type}: ${txt}${href ? ' -> ' + href : ''}`);
                        if (out.length >= 40) break;
                    }
                    return out;
                }""")
                if els:
                    out.append("Interactive Elements (top 40):\n" + "\n".join(f"- {e}" for e in els))
            except Exception:
                pass
        out.append("Visible Text:\n" + (text or "(empty)"))
        return "\n\n".join(out)

    def _handle(self, state, op, args):
        if op == "browser_close":
            self._close_objs(state)
            return "Browser closed and RAM freed.", False

        page = self._ensure_page(state)

        if op == "browser_navigate":
            url = str(args.get("url") or "").strip()
            if not url:
                return "Missing required parameter: url", True
            if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
                url = "https://" + url
            wait_until = str(args.get("wait_until") or "domcontentloaded")
            if wait_until not in ("load", "domcontentloaded", "networkidle", "commit"):
                wait_until = "domcontentloaded"
            timeout_ms = min(max(int(args.get("timeout") or 30), 5), 120) * 1000
            resp = page.goto(url, wait_until=wait_until, timeout=timeout_ms)
            status = resp.status if resp is not None else "n/a"
            return f"HTTP Status: {status}\n" + self._page_summary(page, include_elements=True), False

        if op == "browser_action":
            action = str(args.get("action") or "").strip().lower()
            selector = str(args.get("selector") or "").strip()
            value = str(args.get("value") or "")
            if action == "click":
                if not selector:
                    return "Missing selector for click", True
                page.locator(selector).first.click(timeout=15000)
                page.wait_for_timeout(500)
                return self._page_summary(page, include_elements=True), False
            if action == "fill":
                if not selector:
                    return "Missing selector for fill", True
                page.locator(selector).first.fill(value, timeout=15000)
                return f"Filled {selector!r} on {page.url}", False
            if action == "press":
                key = value or "Enter"
                if selector:
                    page.locator(selector).first.press(key, timeout=15000)
                else:
                    page.keyboard.press(key)
                page.wait_for_timeout(500)
                return self._page_summary(page, include_elements=True), False
            if action == "select":
                if not selector:
                    return "Missing selector for select", True
                page.locator(selector).first.select_option(value, timeout=15000)
                return f"Selected {value!r} on {selector!r}", False
            if action == "scroll":
                dy = int(value) if value.lstrip("-").isdigit() else 700
                page.evaluate(f"window.scrollBy(0, {dy})")
                page.wait_for_timeout(300)
                return self._page_summary(page, include_elements=False), False
            if action == "wait":
                if selector:
                    page.wait_for_selector(selector, timeout=20000)
                    return f"Selector {selector!r} appeared on {page.url}", False
                ms = min(max(int(float(value or "2") * 1000), 100), 15000)
                page.wait_for_timeout(ms)
                return self._page_summary(page, include_elements=False), False
            if action == "eval_js":
                js = str(args.get("js") or value or "").strip()
                if not js:
                    return "Missing js code for eval_js", True
                res = page.evaluate(js)
                txt = json.dumps(res, ensure_ascii=False, indent=2) if not isinstance(res, str) else res
                if len(txt) > 12000:
                    txt = txt[:12000] + "\n...[truncated]..."
                return txt, False
            if action == "back":
                page.go_back(wait_until="domcontentloaded", timeout=20000)
                return self._page_summary(page, include_elements=True), False
            if action == "reload":
                page.reload(wait_until="domcontentloaded", timeout=20000)
                return self._page_summary(page, include_elements=True), False
            return f"Unsupported action: {action}", True

        if op == "browser_inspect":
            mode = str(args.get("mode") or "text").strip().lower()
            selector = str(args.get("selector") or "").strip()
            if mode == "text":
                txt = page.locator(selector).first.inner_text() if selector else page.inner_text("body")
                txt = re.sub(r"\n{3,}", "\n\n", (txt or "")).strip()
                return (txt[:14000] + "\n...[truncated]..." if len(txt) > 14000 else txt), False
            if mode == "html":
                raw = page.locator(selector).first.inner_html() if selector else page.content()
                return (raw[:14000] + "\n...[truncated]..." if len(raw) > 14000 else raw), False
            if mode == "links":
                links = page.evaluate("""() => Array.from(document.querySelectorAll('a[href]'))
                    .map(a => `${(a.innerText || '').trim().slice(0, 60)} -> ${a.href}`)
                    .slice(0, 150)""")
                return "\n".join(links) or "(no links)", False
            if mode == "screenshot":
                default_shot = os.path.join(MCP_WORKDIR, "screenshot.png")
                spath = os.path.expanduser(str(args.get("save_path") or default_shot))
                if not os.path.isabs(spath):
                    spath = os.path.join(MCP_WORKDIR, spath)
                os.makedirs(os.path.dirname(spath) or MCP_WORKDIR, exist_ok=True)
                page.screenshot(path=spath, full_page=bool(args.get("full_page", False)))
                sz = os.path.getsize(spath)
                return f"Saved screenshot ({sz:,} bytes) to {spath} | URL: {page.url}", False
            return f"Unsupported inspect mode: {mode}", True

        return f"Unknown browser op: {op}", True

    def _loop(self):
        state = {"pw": None, "browser": None, "context": None, "page": None}
        while True:
            op, args, resp_q = self._q.get()
            if op == "__stop__":
                self._close_objs(state)
                resp_q.put(("stopped", False))
                break
            try:
                out, is_err = self._handle(state, op, args)
                resp_q.put((out, is_err))
            except Exception as e:
                resp_q.put((f"Browser ({BROWSER_ENGINE}) error: {e}", True))

    def call(self, op, args, timeout=130):
        if self._stopped:
            return "Browser worker stopped.", True
        if BROWSER_ENGINE not in ("cloakbrowser", "playwright"):
            return f"Browser runtime unavailable ({BROWSER_STATUS_NOTE}).", True
        resp_q = queue.Queue(maxsize=1)
        self._q.put((op, args, resp_q))
        try:
            return resp_q.get(timeout=timeout)
        except queue.Empty:
            return f"Browser operation {op} timed out.", True

    def stop(self):
        if self._stopped:
            return
        self._stopped = True
        resp_q = queue.Queue(maxsize=1)
        self._q.put(("__stop__", {}, resp_q))
        try:
            resp_q.get(timeout=10)
        except Exception:
            pass


browser_worker = BrowserWorker()


# --- Streamable HTTP MCP (/mcp) ---
MCP_TOOLS = [
    {
        "name": "run_command",
        "description": f"Execute a bash command inside this SaladCloud Ubuntu workspace (default cwd: {MCP_WORKDIR}).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to run in bash"},
                "cwd": {"type": "string", "description": f"Working directory (default {MCP_WORKDIR})"},
                "timeout": {"type": "integer", "description": "Timeout seconds (default 90, max 300)"},
            },
            "required": ["command"],
        },
    },
    {
        "name": "read_file",
        "description": "Read a text file from the container filesystem.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path"},
                "start_line": {"type": "integer", "description": "Optional 1-based start line"},
                "end_line": {"type": "integer", "description": "Optional 1-based end line"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": f"Create or overwrite a file in the workspace (relative paths go under {MCP_WORKDIR}).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path"},
                "content": {"type": "string", "description": "Full text content to write"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "edit_file",
        "description": "Replace exact text inside an existing file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path"},
                "old_text": {"type": "string", "description": "Exact substring to replace"},
                "new_text": {"type": "string", "description": "Replacement text"},
                "replace_all": {"type": "boolean", "description": "Replace all occurrences (default false)"},
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
    {
        "name": "list_dir",
        "description": "List files and subdirectories with sizes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": f"Directory path (default {MCP_WORKDIR})"},
            },
        },
    },
    {
        "name": "search_files",
        "description": "Search file contents recursively (regex/substring).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regex or text pattern to search for"},
                "path": {"type": "string", "description": f"Directory or file to search (default {MCP_WORKDIR})"},
                "glob": {"type": "string", "description": "Optional filename filter (e.g. *.py, *.txt)"},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "browser_navigate",
        "description": "Open a URL in CloakBrowser (headless stealth Chromium) and return status, title, interactive elements, and visible text.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Target URL"},
                "wait_until": {"type": "string", "enum": ["domcontentloaded", "load", "networkidle", "commit"], "description": "Wait condition (default domcontentloaded)"},
                "timeout": {"type": "integer", "description": "Timeout seconds (default 30)"},
            },
            "required": ["url"],
        },
    },
    {
        "name": "browser_action",
        "description": "Interact with the open CloakBrowser page: click, fill, press, select, scroll, wait, eval_js, back, or reload.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["click", "fill", "press", "select", "scroll", "wait", "eval_js", "back", "reload"], "description": "Action to perform"},
                "selector": {"type": "string", "description": "CSS/text selector (for click, fill, press, select, wait)"},
                "value": {"type": "string", "description": "Text to fill, key to press, option to select, scroll pixels, or wait seconds"},
                "js": {"type": "string", "description": "JavaScript expression to evaluate (for eval_js)"},
            },
            "required": ["action"],
        },
    },
    {
        "name": "browser_inspect",
        "description": "Inspect the open CloakBrowser page: extract text, html, links, or save a PNG screenshot.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["text", "html", "links", "screenshot"], "description": "Inspection mode"},
                "selector": {"type": "string", "description": "Optional CSS selector scope (for text/html)"},
                "save_path": {"type": "string", "description": f"Screenshot output path (default {MCP_WORKDIR}/screenshot.png)"},
                "full_page": {"type": "boolean", "description": "Capture full scrollable page screenshot (default false)"},
            },
            "required": ["mode"],
        },
    },
    {
        "name": "browser_close",
        "description": "Close the CloakBrowser session to free RAM.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _run_cmd_list(cmd, cwd=MCP_WORKDIR, timeout=120):
    res = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    out = res.stdout or ""
    if len(out) > 16000:
        out = out[:8000] + "\n...[truncated]...\n" + out[-8000:]
    return f"[exit={res.returncode}]\n{out}".strip(), (res.returncode != 0)


def _resolve_path(raw_path, default_path=MCP_WORKDIR):
    path = os.path.expanduser(str(raw_path or default_path))
    if not os.path.isabs(path):
        path = os.path.join(MCP_WORKDIR, path)
    return path


def execute_mcp_tool(name, args):
    args = args if isinstance(args, dict) else {}
    try:
        if name in ("browser_navigate", "browser_action", "browser_inspect", "browser_close"):
            return browser_worker.call(name, args)

        if name == "run_command":
            cmd = str(args.get("command") or "").strip()
            if not cmd:
                return "Missing required parameter: command", True
            cwd = str(args.get("cwd") or MCP_WORKDIR)
            if not os.path.isdir(cwd):
                cwd = MCP_WORKDIR
            timeout = min(max(int(args.get("timeout") or 90), 1), 300)
            return _run_cmd_list(["bash", "-lc", cmd], cwd=cwd, timeout=timeout)

        if name == "read_file":
            path = _resolve_path(args.get("path"))
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
            s = max(int(args.get("start_line") or 1) - 1, 0)
            e = int(args.get("end_line") or len(lines))
            text = "".join(lines[s:e])
            if len(text) > 16000:
                text = text[:16000] + "\n...[truncated]..."
            return text, False

        if name == "write_file":
            path = _resolve_path(args.get("path"))
            os.makedirs(os.path.dirname(path) or MCP_WORKDIR, exist_ok=True)
            content = str(args.get("content") or "")
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return f"Wrote {len(content)} bytes to {path}", False

        if name == "edit_file":
            path = _resolve_path(args.get("path"))
            old_text = str(args.get("old_text") or "")
            new_text = str(args.get("new_text") or "")
            if not old_text:
                return "Missing old_text", True
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                src = f.read()
            if old_text not in src:
                return f"old_text not found in {path}", True
            replace_all = bool(args.get("replace_all", False))
            count = src.count(old_text) if replace_all else 1
            updated = src.replace(old_text, new_text) if replace_all else src.replace(old_text, new_text, 1)
            with open(path, "w", encoding="utf-8") as f:
                f.write(updated)
            return f"Replaced {count} occurrence(s) in {path}", False

        if name == "list_dir":
            path = _resolve_path(args.get("path"), MCP_WORKDIR)
            entries = sorted(os.listdir(path))
            lines = []
            for item in entries[:250]:
                full = os.path.join(path, item)
                if os.path.isdir(full):
                    lines.append(f"{item}/")
                else:
                    try:
                        sz = os.path.getsize(full)
                        lines.append(f"{item}  ({sz:,} B)")
                    except Exception:
                        lines.append(item)
            return "\n".join(lines) or "(empty directory)", False

        if name == "search_files":
            pattern = str(args.get("pattern") or "").strip()
            if not pattern:
                return "Missing pattern", True
            root = _resolve_path(args.get("path"), MCP_WORKDIR)
            fglob = str(args.get("glob") or "").strip()
            if shutil.which("rg"):
                cmd = ["rg", "-n", "--max-count", "50", "--max-columns", "200"]
                if fglob:
                    cmd += ["--glob", fglob]
                cmd += [pattern, root]
                out, _ = _run_cmd_list(cmd, timeout=30)
                return out, False
            rx = re.compile(pattern)
            hits = []
            for dirpath, _, filenames in os.walk(root):
                for fn in filenames:
                    if fglob and not fnmatch.fnmatch(fn, fglob):
                        continue
                    fp = os.path.join(dirpath, fn)
                    try:
                        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                            for idx, line in enumerate(f, 1):
                                if rx.search(line):
                                    hits.append(f"{fp}:{idx}:{line.rstrip()[:200]}")
                                    if len(hits) >= 200:
                                        return "\n".join(hits), False
                    except Exception:
                        pass
            return "\n".join(hits) or "(no matches)", False

        return f"Unknown tool: {name}", True
    except subprocess.TimeoutExpired:
        return "Command timed out.", True
    except Exception as e:
        return f"Tool error: {e}", True


def handle_mcp_jsonrpc(req_obj):
    if not isinstance(req_obj, dict):
        return 400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
    method = req_obj.get("method")
    req_id = req_obj.get("id")
    params = req_obj.get("params") or {}

    if req_id is None:
        return 202, None

    if method == "initialize":
        proto = params.get("protocolVersion") or "2025-03-26"
        return 200, {
            "jsonrpc": "2.0", "id": req_id,
            "result": {
                "protocolVersion": proto,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "salad-workspace-cloakbrowser-mcp", "version": "1.2.0"},
            },
        }
    if method == "ping":
        return 200, {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return 200, {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}
    if method == "resources/list":
        return 200, {"jsonrpc": "2.0", "id": req_id, "result": {"resources": []}}
    if method == "prompts/list":
        return 200, {"jsonrpc": "2.0", "id": req_id, "result": {"prompts": []}}
    if method == "tools/call":
        tname = params.get("name", "")
        targs = params.get("arguments") or {}
        log(f"MCP tool call: {tname}")
        output, is_err = execute_mcp_tool(tname, targs)
        log(f"MCP tool done: {tname} ({'error' if is_err else 'ok'})")
        return 200, {
            "jsonrpc": "2.0", "id": req_id,
            "result": {"content": [{"type": "text", "text": output}], "isError": is_err},
        }
    return 200, {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def sanitize_tool_history(payload):
    """Repair malformed tool_calls args and flatten list-format MCP tool outputs."""
    repaired = 0
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return 0
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "tool" and isinstance(msg.get("content"), list):
            parts = []
            for blk in msg["content"]:
                if isinstance(blk, dict) and isinstance(blk.get("text"), str):
                    parts.append(blk["text"])
                elif isinstance(blk, str):
                    parts.append(blk)
                else:
                    parts.append(json.dumps(blk))
            msg["content"] = "\n".join(parts)
            repaired += 1

        tcalls = msg.get("tool_calls")
        if not isinstance(tcalls, list):
            continue
        for tc in tcalls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function")
            if not isinstance(fn, dict):
                continue
            args = fn.get("arguments")
            if args is None:
                fn["arguments"] = "{}"
                repaired += 1
                continue
            if isinstance(args, dict):
                fn["arguments"] = json.dumps(args)
                repaired += 1
                continue
            if not isinstance(args, str):
                fn["arguments"] = json.dumps({"value": args})
                repaired += 1
                continue
            stripped = args.strip()
            if not stripped:
                fn["arguments"] = "{}"
                repaired += 1
                continue
            try:
                parsed = json.loads(stripped)
                if not isinstance(parsed, dict):
                    fn["arguments"] = json.dumps({"value": parsed})
                    repaired += 1
                continue
            except Exception:
                pass

            fixed = None
            for suffix in ("}", '"}', '"]}', "}}", '"}}', '"]}}'):
                try:
                    candidate = json.loads(stripped + suffix)
                    if isinstance(candidate, dict):
                        fixed = json.dumps(candidate)
                        break
                except Exception:
                    continue
            fn["arguments"] = fixed if fixed is not None else json.dumps({"_truncated_args": stripped})
            repaired += 1
    return repaired


def fit_context_budget(payload, max_ctx):
    """Compact older tool dumps first, then drop oldest turns cleanly so HTTP 400 never triggers."""
    messages = payload.get("messages")
    if not isinstance(messages, list) or len(messages) <= 2:
        return 0

    try:
        max_out = min(int(payload.get("max_tokens") or 4096), 8192)
    except Exception:
        max_out = 4096
    char_budget = int(max(max_ctx - max_out - 4096, 8192) * 2.7)
    tools_chars = len(json.dumps(payload.get("tools") or []))

    def total_chars():
        return tools_chars + sum(len(json.dumps(m)) for m in messages)

    if total_chars() <= char_budget:
        return 0

    trimmed = 0
    for msg in messages[:-4]:
        if isinstance(msg, dict) and msg.get("role") == "tool" and isinstance(msg.get("content"), str):
            c = msg["content"]
            if len(c) > 1200:
                msg["content"] = c[:500] + "\n...[older tool output compacted]...\n" + c[-500:]
                trimmed += 1
                if total_chars() <= char_budget:
                    return trimmed

    sys_end = 0
    while sys_end < len(messages) and isinstance(messages[sys_end], dict) and messages[sys_end].get("role") == "system":
        sys_end += 1

    while total_chars() > char_budget and len(messages) - sys_end > 4:
        messages.pop(sys_end)
        trimmed += 1
        while (
            len(messages) - sys_end > 2
            and isinstance(messages[sys_end], dict)
            and messages[sys_end].get("role") != "user"
        ):
            messages.pop(sys_end)
            trimmed += 1

    if total_chars() > char_budget:
        for msg in messages[sys_end:]:
            if isinstance(msg, dict) and msg.get("role") == "tool" and isinstance(msg.get("content"), str):
                c = msg["content"]
                if len(c) > 4000:
                    msg["content"] = c[:1800] + "\n...[tool output compacted to fit ctx]...\n" + c[-1800:]
                    trimmed += 1
                    if total_chars() <= char_budget:
                        break
    return trimmed


def detect_verbatim_loop(buf, min_chunk=24, max_chunk=240, repeats=3):
    """Return True if the tail of streamed output repeats the same phrase N consecutive times."""
    tail = buf[-(max_chunk * repeats):]
    if len(tail) < min_chunk * repeats:
        return False
    upper = min(max_chunk, len(tail) // repeats)
    for size in range(min_chunk, upper + 1):
        chunk = tail[-size:]
        stripped = chunk.strip()
        if len(stripped) < 12 or len(set(stripped)) < 5:
            continue
        if tail.endswith(chunk * repeats):
            return True
    return False


THINK_TAG_RE = re.compile(r"<think>[\s\S]*?</think>\s*", re.IGNORECASE)


def apply_strict_split(payload, use_thinking=False):
    """
    Qwen4-35B-A3B 2-Mode Split + Loopguard Jinja Template:
    - Model #1 (non '-think'): Exact Qwen4 Non-Thinking settings.
    - Model #2 ('-think')    : Follows client thinking toggle with a HARD reasoning token cap.
    """
    existing_kwargs = payload.get("chat_template_kwargs")
    if not isinstance(existing_kwargs, dict):
        existing_kwargs = {}

    raw_effort = payload.get("reasoning_effort")
    if raw_effort is None and isinstance(payload.get("reasoning"), dict):
        raw_effort = payload["reasoning"].get("effort")
    effort_str = str(raw_effort).strip().lower() if raw_effort is not None else ""

    explicit_off = (
        effort_str in ("none", "off", "false", "0", "disabled")
        or payload.get("enable_thinking") is False
        or payload.get("think") is False
        or existing_kwargs.get("enable_thinking") is False
    )
    explicit_on = (
        bool(effort_str and effort_str not in ("none", "off", "false", "0", "disabled"))
        or payload.get("enable_thinking") is True
        or payload.get("think") is True
        or existing_kwargs.get("enable_thinking") is True
    )

    should_think = use_thinking and explicit_on and not explicit_off

    if not should_think:
        payload.pop("reasoning", None)
        payload.pop("reasoning_effort", None)
        payload["enable_thinking"] = False
        payload["think"] = False
        payload["reasoning_budget"] = 0
        payload["thinking_budget_tokens"] = 0
        payload["reasoning_budget_tokens"] = 0
        existing_kwargs["enable_thinking"] = False
        existing_kwargs["clear_thinking"] = True
        existing_kwargs.pop("reasoning_effort", None)
        payload["chat_template_kwargs"] = existing_kwargs

        for msg in payload.get("messages") or []:
            if isinstance(msg, dict):
                msg.pop("reasoning_content", None)
                msg.pop("reasoning", None)
                if msg.get("role") == "assistant" and isinstance(msg.get("content"), str) and "<think>" in msg["content"]:
                    msg["content"] = THINK_TAG_RE.sub("", msg["content"])

        payload["temperature"] = NONTHINK_TEMP
        payload["top_p"] = NONTHINK_TOP_P
        payload["top_k"] = NONTHINK_TOP_K
        payload["min_p"] = NONTHINK_MIN_P
        payload["presence_penalty"] = NONTHINK_PRESENCE_PENALTY
        payload["repeat_penalty"] = NONTHINK_REPEAT_PENALTY
        return "FAST(no-think)"

    budget = THINK_HARD_BUDGET
    payload.pop("reasoning", None)
    payload.pop("reasoning_effort", None)
    payload["enable_thinking"] = True
    payload["think"] = True
    payload["reasoning_budget"] = budget
    payload["thinking_budget_tokens"] = budget
    payload["reasoning_budget_tokens"] = budget
    existing_kwargs["enable_thinking"] = True
    existing_kwargs.pop("reasoning_effort", None)
    payload["chat_template_kwargs"] = existing_kwargs

    payload["temperature"] = THINK_TEMP
    payload["top_p"] = THINK_TOP_P
    payload["top_k"] = THINK_TOP_K
    payload["min_p"] = THINK_MIN_P
    payload["presence_penalty"] = THINK_PRESENCE_PENALTY
    payload["repeat_penalty"] = THINK_REPEAT_PENALTY
    return f"THINK(cap={budget})"


def start_llama_server(ctx_val, kv_type, batch_val, ubatch_val, alias_name, use_mtp=False):
    global llama_proc, llama_log_fh
    subprocess.run("pkill -9 -x llama-server || true", shell=True)
    time.sleep(1.0)

    llama_bin = RUNTIME["llama_bin"]
    llama_help = RUNTIME["llama_help"]
    devices_out = RUNTIME["devices_out"]
    gpu_count = RUNTIME["gpu_count"]
    gpu_label = RUNTIME["gpu_label"]

    cmd = ["stdbuf", "-oL", "-eL", llama_bin] if shutil.which("stdbuf") else [llama_bin]
    cmd += [
        "-m", RUNTIME["gguf_path"],
        "--host", "127.0.0.1",
        "--port", str(LLAMA_PORT),
        "--alias", alias_name,
        "-c", str(ctx_val),
        "-b", str(batch_val),
        "-ub", str(ubatch_val),
        "-ngl", "999",
        "-np", "1",
        "-t", CPU_THREADS,
        "-ctk", kv_type,
        "-ctv", kv_type,
    ]
    if gpu_count > 1:
        if "--split-mode" in llama_help:
            cmd += ["--split-mode", "layer"]
    elif "--device" in llama_help and "CUDA0" in devices_out:
        cmd += ["--device", "CUDA0"]

    if "--flash-attn" in llama_help and "P100" not in gpu_label.upper():
        cmd += ["-fa", "on"]
    if "--fit" in llama_help:
        cmd += ["--fit", "off"]
    if "--load-mode" in llama_help:
        cmd += ["--load-mode", "mmap"]
    if "--lazy-mode" in llama_help:
        cmd += ["--lazy-mode", "on"]
    if "--no-warmup" in llama_help:
        cmd += ["--no-warmup"]
    if "--jinja" in llama_help:
        cmd += ["--jinja"]
    if RUNTIME["loopguard_tpl_path"] and "--chat-template-file" in llama_help:
        cmd += ["--chat-template-file", RUNTIME["loopguard_tpl_path"]]
    if "--reasoning-format" in llama_help:
        cmd += ["--reasoning-format", "deepseek"]
    if "--reasoning-budget-message" in llama_help:
        cmd += ["--reasoning-budget-message", BUDGET_WRAP_MSG]
    if "--timeout" in llama_help:
        cmd += ["--timeout", str(UPSTREAM_TIMEOUT)]
    if RUNTIME["lora_path"] and "--lora" in llama_help:
        cmd += ["--lora", RUNTIME["lora_path"]]
    if use_mtp and RUNTIME["has_mtp"] and "--spec-type" in llama_help:
        cmd += ["--spec-type", "draft-mtp"]
        if "--spec-draft-n-max" in llama_help:
            cmd += ["--spec-draft-n-max", "2"]
        if "--spec-draft-p-min" in llama_help:
            cmd += ["--spec-draft-p-min", "0.65"]
    if "--cache-reuse" in llama_help:
        cmd += ["--cache-reuse", "256"]

    if llama_log_fh is not None:
        try:
            llama_log_fh.close()
        except Exception:
            pass
    llama_log_fh = open("/tmp/llama_server.log", "wb", buffering=0)
    llama_proc = subprocess.Popen(
        cmd,
        env=RUNTIME["llama_env"],
        cwd=RUNTIME["llama_cwd"],
        stdout=llama_log_fh,
        stderr=subprocess.STDOUT,
    )

    for _ in range(180):
        if llama_proc.poll() is not None:
            raise RuntimeError(f"llama-server exited ({llama_proc.returncode}):\n" + tail_log("/tmp/llama_server.log", 20))
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{LLAMA_PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return cmd
        except Exception:
            time.sleep(1)
    raise RuntimeError("llama-server did not become healthy in time:\n" + tail_log("/tmp/llama_server.log", 20))


def check_full_gpu_offload(used_mb):
    if used_mb < 3500:
        return False, f"only {used_mb} MiB in VRAM (CPU fallback)"
    log_txt = tail_log("/tmp/llama_server.log", 350)
    m = re.search(r"offloaded\s+(\d+)/(\d+)\s+layers\s+to\s+GPU", log_txt)
    if m:
        return int(m.group(1)) == int(m.group(2)), f"{m.group(1)}/{m.group(2)} layers GPU (PLE lazy-mmap)"
    return True, f"VRAM active ({used_mb} MiB, PLE lazy-mmap)"


def smoke_test_tool_and_think(model_name):
    """Verify Model #1 emits a valid tool call with ZERO thinking, and Model #2 emits capped reasoning."""
    tools_def = [{
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Execute a bash command.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    }]
    try:
        p1 = {
            "model": model_name, "stream": False, "max_tokens": 200, "cache_prompt": True,
            "enable_thinking": False, "think": False,
            "reasoning_budget": 0, "thinking_budget_tokens": 0, "reasoning_budget_tokens": 0,
            "temperature": NONTHINK_TEMP, "top_p": NONTHINK_TOP_P, "top_k": NONTHINK_TOP_K,
            "min_p": NONTHINK_MIN_P, "presence_penalty": NONTHINK_PRESENCE_PENALTY,
            "repeat_penalty": NONTHINK_REPEAT_PENALTY,
            "chat_template_kwargs": {"enable_thinking": False, "clear_thinking": True},
            "messages": [{"role": "user", "content": "Run `pwd` using run_command."}],
            "tools": tools_def,
        }
        req1 = urllib.request.Request(
            f"http://127.0.0.1:{LLAMA_PORT}/v1/chat/completions",
            data=json.dumps(p1).encode("utf-8"), headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req1, timeout=180) as r1:
            m1 = json.loads(r1.read().decode("utf-8", errors="replace")).get("choices", [{}])[0].get("message", {})
        tcalls = m1.get("tool_calls") or []
        leaked = bool((m1.get("reasoning_content") or m1.get("reasoning") or "").strip())
        fast_res = (
            f"PASS ({tcalls[0]['function']['name']}, {'LEAKED_THINK' if leaked else 'no-think'})"
            if tcalls else f"NO_TOOL ({'LEAKED_THINK' if leaked else 'no-think'})"
        )
    except Exception as e:
        fast_res = f"ERR ({e})"

    try:
        p2 = {
            "model": model_name, "stream": False, "max_tokens": 384, "cache_prompt": True,
            "enable_thinking": True, "think": True,
            "reasoning_budget": 256, "thinking_budget_tokens": 256, "reasoning_budget_tokens": 256,
            "temperature": THINK_TEMP, "top_p": THINK_TOP_P, "top_k": THINK_TOP_K,
            "min_p": THINK_MIN_P, "presence_penalty": THINK_PRESENCE_PENALTY,
            "repeat_penalty": THINK_REPEAT_PENALTY,
            "chat_template_kwargs": {"enable_thinking": True},
            "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
        }
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{LLAMA_PORT}/v1/chat/completions",
            data=json.dumps(p2).encode("utf-8"), headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req2, timeout=180) as r2:
            m2 = json.loads(r2.read().decode("utf-8", errors="replace")).get("choices", [{}])[0].get("message", {})
        think_res = "PASS" if (m2.get("reasoning_content") or m2.get("reasoning") or "").strip() else "NO"
    except Exception as e:
        think_res = f"ERR ({e})"

    return f"ToolCall={fast_res} | Think={think_res}"


def reset_llama_slot():
    with llama_lock:
        RUNTIME["ready"] = False
        set_phase("Recovering: restarting llama-server...")
        try:
            start_llama_server(
                RUNTIME["chosen_ctx"],
                RUNTIME["chosen_kv"],
                RUNTIME["chosen_b"],
                RUNTIME["chosen_ub"],
                RUNTIME["served_model"],
                use_mtp=RUNTIME["chosen_mtp"],
            )
            RUNTIME["ready"] = True
            set_phase("ready")
        except Exception as e:
            set_phase(f"recovery error: {e}")


def force_close_conn(conn):
    if conn is None:
        return
    try:
        if getattr(conn, "sock", None) is not None:
            conn.sock.shutdown(socket.SHUT_RDWR)
    except Exception:
        pass
    try:
        conn.close()
    except Exception:
        pass


# --- Dual-Stack IPv6 Proxy Server (:: on PORT=8080) ---
class ReuseThreadingHTTPServerV6(http.server.ThreadingHTTPServer):
    address_family = socket.AF_INET6
    allow_reuse_address = True
    daemon_threads = True

    def server_bind(self):
        try:
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        except OSError:
            pass
        super().server_bind()

    def handle_error(self, request, client_address):
        _, exc, _ = sys.exc_info()
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, OSError)):
            return
        super().handle_error(request, client_address)


class KeepAliveProxy(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _clean_path(self):
        return self.path.split("?", 1)[0].rstrip("/") or "/"

    def _send_json(self, code, obj=None, extra_headers=None):
        data = b"" if obj is None else json.dumps(obj).encode("utf-8")
        try:
            self.send_response(code)
            if obj is not None:
                self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Expose-Headers", "Mcp-Session-Id")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            if data and self.command != "HEAD":
                self.wfile.write(data)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _is_mcp_path(self):
        return ENABLE_WORKSPACE_MCP and self._clean_path() == "/mcp"

    def _check_mcp_auth(self):
        auth = (self.headers.get("Authorization") or "").strip()
        return auth == f"Bearer {MCP_TOKEN}" or auth == MCP_TOKEN

    def _check_api_auth(self):
        if not API_KEY:
            return True
        auth = (self.headers.get("Authorization") or "").strip()
        return auth == f"Bearer {API_KEY}" or auth == API_KEY

    def do_OPTIONS(self):
        try:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS, HEAD")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Access-Control-Expose-Headers", "Mcp-Session-Id")
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def do_GET(self):
        cpath = self._clean_path()

        # SaladCloud Readiness Probe (always unauthenticated)
        if cpath == "/health":
            if RUNTIME["ready"] and llama_proc is not None and llama_proc.poll() is None:
                self._send_json(200, {
                    "status": "ok",
                    "model": RUNTIME["served_model"],
                    "think_model": RUNTIME["think_model"],
                    "ctx": int(RUNTIME["chosen_ctx"]),
                    "mcp": ENABLE_WORKSPACE_MCP,
                    "browser": BROWSER_ENGINE,
                })
            else:
                self._send_json(503, {"status": "starting", "phase": RUNTIME["phase"]})
            return

        if cpath == "/":
            self._send_json(200, {
                "service": "qwen4-salad-proxy",
                "ready": RUNTIME["ready"],
                "phase": RUNTIME["phase"],
            })
            return

        if self._is_mcp_path():
            self._send_json(405, {"error": "Use POST /mcp for Streamable HTTP JSON-RPC"}, {"Allow": "POST, DELETE, OPTIONS"})
            return

        if not self._check_api_auth():
            self._send_json(401, {"error": "Unauthorized: set Authorization: Bearer <API_KEY>"})
            return

        if not RUNTIME["ready"]:
            self._send_json(503, {"error": "Model is still starting", "phase": RUNTIME["phase"]})
            return

        if cpath == "/v1/models":
            now_ts = int(time.time())
            ctx_int = int(RUNTIME["chosen_ctx"])
            owner = HF_REPO.split("/")[0]
            self._send_json(200, {
                "object": "list",
                "data": [
                    {"id": RUNTIME["served_model"], "object": "model", "created": now_ts, "owned_by": owner, "context_length": ctx_int},
                    {"id": RUNTIME["think_model"], "object": "model", "created": now_ts, "owned_by": owner, "context_length": ctx_int},
                ],
            })
            return

        self._proxy()

    def do_HEAD(self):
        cpath = self._clean_path()
        if cpath == "/health":
            ok = RUNTIME["ready"] and llama_proc is not None and llama_proc.poll() is None
            self._send_json(200 if ok else 503, {"status": "ok" if ok else "starting"})
            return
        if not self._check_api_auth():
            self._send_json(401, {"error": "Unauthorized"})
            return
        if not RUNTIME["ready"]:
            self._send_json(503, {"error": "Starting"})
            return
        self._proxy()

    def do_DELETE(self):
        if self._is_mcp_path():
            if not self._check_mcp_auth():
                self._send_json(401, {"error": "Unauthorized"})
                return
            self._send_json(200, {"ok": True})
            return
        if not self._check_api_auth():
            self._send_json(401, {"error": "Unauthorized"})
            return
        self._proxy()

    def do_POST(self):
        if self._is_mcp_path():
            if not self._check_mcp_auth():
                self._send_json(401, {"error": "Unauthorized: set Authorization: Bearer <MCP_TOKEN>"})
                return
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req_obj = json.loads(raw.decode("utf-8", errors="replace"))
            except Exception:
                self._send_json(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
                return
            code, resp_obj = handle_mcp_jsonrpc(req_obj)
            self._send_json(code, resp_obj, {"Mcp-Session-Id": "salad-workspace-cloakbrowser-mcp"})
            return

        if not self._check_api_auth():
            self._send_json(401, {"error": "Unauthorized: set Authorization: Bearer <API_KEY>"})
            return

        if not RUNTIME["ready"]:
            self._send_json(503, {"error": "Model is still starting", "phase": RUNTIME["phase"]})
            return

        self._proxy()

    def do_PUT(self):
        if not self._check_api_auth():
            self._send_json(401, {"error": "Unauthorized"})
            return
        self._proxy()

    def _proxy(self):
        length = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(length) if length > 0 else b""

        is_stream = False
        tool_count = 0
        repaired_count = 0
        trimmed_count = 0
        mode_tag = ""
        if self.command == "POST" and body:
            try:
                payload = json.loads(body)
                if isinstance(payload, dict):
                    if isinstance(payload.get("tools"), list):
                        tool_count = len(payload["tools"])
                    req_model = str(payload.get("model") or "")
                    use_thinking = req_model.endswith("-think")
                    payload["model"] = RUNTIME["served_model"]
                    if self.path.startswith("/v1/") and "cache_prompt" not in payload:
                        payload["cache_prompt"] = True
                    if self.path.startswith("/v1/chat/completions"):
                        mode_tag = apply_strict_split(payload, use_thinking=use_thinking)
                    repaired_count = sanitize_tool_history(payload)
                    trimmed_count = fit_context_budget(payload, int(RUNTIME["chosen_ctx"]))
                    body = json.dumps(payload).encode("utf-8")
                    is_stream = bool(payload.get("stream", False))
            except Exception:
                pass

        skip = {"host", "content-length", "transfer-encoding", "connection", "accept-encoding", "authorization"}
        fwd_headers = {k: v for k, v in self.headers.items() if k.lower() not in skip}
        fwd_headers["Host"] = f"127.0.0.1:{LLAMA_PORT}"
        if body:
            fwd_headers["Content-Length"] = str(len(body))

        if is_stream:
            self._handle_stream(body, fwd_headers, tool_count, repaired_count, mode_tag, trimmed_count)
        else:
            self._handle_non_stream(body, fwd_headers)

    def _handle_non_stream(self, body, fwd_headers):
        conn = None
        headers_sent = False
        try:
            conn = http.client.HTTPConnection("127.0.0.1", LLAMA_PORT, timeout=UPSTREAM_TIMEOUT)
            conn.request(self.command, self.path, body=body, headers=fwd_headers)
            resp = conn.getresponse()
            data = resp.read()

            headers_sent = True
            self.send_response(resp.status, resp.reason)
            hop = {"transfer-encoding", "connection", "keep-alive", "proxy-authenticate",
                   "proxy-authorization", "te", "trailers", "upgrade", "content-length"}
            for k, v in resp.getheaders():
                if k.lower() not in hop:
                    self.send_header(k, v)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        except Exception as e:
            if not headers_sent:
                self._send_json(502, {"error": f"Proxy error: {e}"})
        finally:
            force_close_conn(conn)

    def _handle_stream(self, body, fwd_headers, tool_count=0, repaired_count=0, mode_tag="", trimmed_count=0):
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

        def write_chunk(data):
            if not data:
                return
            self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
            self.wfile.flush()

        def format_stream_error(text):
            msg = json.dumps({"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": "stop"}]})
            return f"data: {msg}\n\ndata: [DONE]\n\n".encode("utf-8")

        out_q = queue.Queue()
        conn_ref = {"conn": None}
        aborted = threading.Event()
        started = time.time()
        log_start_offset = get_log_size()
        first_token_t = None
        tok_count = 0
        content_buf = ""
        reason_buf = ""
        loop_stopped = False

        fix_note = f", fixed_args={repaired_count}" if repaired_count else ""
        trim_note = f", trimmed={trimmed_count}" if trimmed_count else ""
        mode_note = f", {mode_tag}" if mode_tag else ""
        meta = f"tools={tool_count}{mode_note}{fix_note}{trim_note}"
        log(f"STREAM START ({len(body):,} bytes, {meta})")

        def worker():
            conn = None
            needs_recovery = False
            try:
                conn = http.client.HTTPConnection("127.0.0.1", LLAMA_PORT, timeout=UPSTREAM_TIMEOUT)
                conn_ref["conn"] = conn
                conn.request(self.command, self.path, body=body, headers=fwd_headers)
                resp = conn.getresponse()
                if resp.status != 200:
                    err = resp.read().decode("utf-8", errors="replace")
                    out_q.put(format_stream_error(f"\n[llama-server HTTP {resp.status}]: {err}"))
                else:
                    while not aborted.is_set():
                        line = resp.readline()
                        if not line:
                            break
                        out_q.put(line)
            except Exception as e:
                if not aborted.is_set():
                    out_q.put(format_stream_error(f"\n[Proxy Error]: {e}\n[log]:\n{tail_log('/tmp/llama_server.log', 10)}"))
                    if isinstance(e, (TimeoutError, socket.timeout)) or "timed out" in str(e).lower():
                        needs_recovery = True
            finally:
                force_close_conn(conn)
                out_q.put(None)
                if needs_recovery:
                    threading.Thread(target=reset_llama_slot, daemon=True).start()

        threading.Thread(target=worker, daemon=True).start()

        client_disconnected = False
        last_ping = time.time()
        try:
            write_chunk(b": connected\n\n")

            while True:
                try:
                    item = out_q.get(timeout=1.5)
                except queue.Empty:
                    now = time.time()
                    if now - last_ping >= KEEPALIVE_INTERVAL:
                        write_chunk(b": keep-alive\n\n")
                        last_ping = now
                    continue

                if item is None:
                    break

                write_chunk(item)
                now = time.time()
                last_ping = now

                s = item.strip()
                if s.startswith(b"data: ") and s != b"data: [DONE]":
                    try:
                        obj = json.loads(s[6:])
                        delta = (obj.get("choices") or [{}])[0].get("delta") or {}
                        if delta.get("tool_calls") or delta.get("reasoning_content") or delta.get("reasoning") or delta.get("content"):
                            if first_token_t is None:
                                first_token_t = now
                            tok_count += 1

                            if ENABLE_LOOP_BREAKER:
                                r_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                                c_piece = delta.get("content") or ""
                                if r_piece:
                                    reason_buf = (reason_buf + r_piece)[-1000:]
                                if c_piece:
                                    content_buf = (content_buf + c_piece)[-1000:]

                                if tok_count % 8 == 0 and (
                                    (c_piece and detect_verbatim_loop(content_buf))
                                    or (r_piece and detect_verbatim_loop(reason_buf))
                                ):
                                    loop_stopped = True
                                    aborted.set()
                                    force_close_conn(conn_ref["conn"])
                                    write_chunk(format_stream_error(
                                        "\n\n[Loop detected — generation stopped cleanly. Delete/regenerate this turn before continuing.]"
                                    ))
                                    break
                    except Exception:
                        pass

            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            elapsed = time.time() - started
            if loop_stopped:
                log(f"STREAM LOOP STOPPED at {tok_count} toks in {elapsed:.1f}s ({meta})")
            else:
                speed = latest_speed_summary(log_start_offset)
                if not speed and first_token_t and tok_count:
                    speed = f"gen={tok_count / max(time.time() - first_token_t, 0.05):.1f} tok/s"
                log(f"STREAM DONE in {elapsed:.1f}s ({tok_count} toks | {speed or 'n/a'} | {meta})")

        except (BrokenPipeError, ConnectionResetError, OSError):
            client_disconnected = True
            aborted.set()
            force_close_conn(conn_ref["conn"])
            log(f"STREAM CANCELLED by client after {time.time() - started:.1f}s")
        finally:
            if not client_disconnected:
                aborted.set()


def bootstrap_and_run():
    # Start IPv6 HTTP server immediately so SaladCloud's /health probe receives 503 during boot
    proxy_server = ReuseThreadingHTTPServerV6(("::", PORT), KeepAliveProxy)
    threading.Thread(target=proxy_server.serve_forever, daemon=True).start()
    log(f"Proxy listening on [::]:{PORT} (GET /health returns 503 until model is loaded)")

    def _handle_sig(signum, _frame):
        log(f"Received signal {signum}; shutting down...")
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    try:
        gpu_label, _, _, _, total_mb, gpu_count = gpu_vram_info()
        if total_mb == 0 or gpu_count == 0:
            raise RuntimeError("No NVIDIA GPU detected.")
        RUNTIME["gpu_label"] = gpu_label
        RUNTIME["gpu_count"] = gpu_count

        # Auto-select safe GSQ quant for SaladCloud WSL2 GPUs
        disk_free_gb = shutil.disk_usage(MODEL_CACHE_DIR).free / (1024 ** 3)
        if VARIANT.lower() == "auto":
            if total_mb >= 29000 and disk_free_gb >= 37:
                resolved_variant = "IQ4_XS-GSQ"   # 32 GB+ GPU (e.g. RTX 5090)
            elif total_mb >= 20000 and disk_free_gb >= 30:
                resolved_variant = "IQ3_S-GSQ"    # 24 GB GPU (RTX 3090 / 4090 with WSL2 headroom)
            else:
                resolved_variant = "IQ2_XXS-GSQ"  # 16 GB GPU
        else:
            resolved_variant = VARIANT

        set_phase(
            f"GPU: {gpu_label} ({total_mb} MiB VRAM) | Disk free: {disk_free_gb:.1f} GiB | Quant: {resolved_variant}"
        )

        # Install workspace CLI + browser runtime
        install_workspace_cli()
        install_browser_runtime()

        # Fetch latest official llama.cpp CUDA 12.8 binary
        llama_bin, llama_env, llama_cwd, devices_out, llama_help, llama_ver = ensure_latest_llama_server()
        RUNTIME.update({
            "llama_bin": llama_bin,
            "llama_env": llama_env,
            "llama_cwd": llama_cwd,
            "devices_out": devices_out,
            "llama_help": llama_help,
            "llama_ver": llama_ver,
        })
        log(f"Verified llama.cpp CUDA binary: {llama_ver}")

        # Download loopguard template + verified Qwen4 shards + optional Repair LoRA
        RUNTIME["loopguard_tpl_path"] = fetch_loopguard_template(MODEL_CACHE_DIR)
        shard_paths, _, lora_path = download_qwen4_shards_and_lora(HF_REPO, resolved_variant, MODEL_CACHE_DIR)
        RUNTIME["gguf_path"] = shard_paths[0]
        RUNTIME["lora_path"] = lora_path
        RUNTIME["has_mtp"] = ENABLE_MTP and gguf_has_mtp(shard_paths[0])

        total_model_gb = sum(os.path.getsize(p) for p in shard_paths) / (1024 ** 3)
        backbone_gb = os.path.getsize(shard_paths[0]) / (1024 ** 3)
        ple_gb = sum(os.path.getsize(p) for p in shard_paths[1:]) / (1024 ** 3)
        RUNTIME["weights_label"] = (
            f"Backbone={backbone_gb:.1f}GiB+PLE={ple_gb:.1f}GiB"
            if len(shard_paths) > 1
            else f"File={total_model_gb:.1f}GiB(PLE lazy-mmap)"
        )

        # Probe 256K -> 192K -> 128K -> 64K -> 32K
        variant_slug = re.sub(r"[^a-z0-9.-]+", "-", resolved_variant.lower()).strip("-")
        chosen = None
        best_fallback = None

        for ctx_try, kv_try, b_try, ub_try, mtp_try in CONFIG_CANDIDATES:
            if mtp_try and not RUNTIME["has_mtp"]:
                continue
            alias_try = f"qwen4-35b-a3b-{variant_slug}-{int(ctx_try) // 1024}k"
            set_phase(
                f"Probing VRAM ({RUNTIME['weights_label']}): "
                f"CTX={int(ctx_try):,} KV={kv_try} -b {b_try} MTP={'ON' if mtp_try else 'OFF'}..."
            )
            try:
                start_llama_server(ctx_try, kv_try, b_try, ub_try, alias_try, use_mtp=mtp_try)
                _, used_mb, min_free_mb, _, _, _ = gpu_vram_info()
                full_gpu, offload_note = check_full_gpu_offload(used_mb)
                if full_gpu:
                    if min_free_mb >= MIN_FREE_VRAM_MIB:
                        chosen = (ctx_try, kv_try, b_try, ub_try, mtp_try, alias_try, min_free_mb, offload_note)
                        break
                    if best_fallback is None or min_free_mb > best_fallback[6]:
                        best_fallback = (ctx_try, kv_try, b_try, ub_try, mtp_try, alias_try, min_free_mb, offload_note)
                    log(f"CTX={int(ctx_try):,} fit ({used_mb} MiB used) with {min_free_mb} MiB free; stepping down...")
                else:
                    log(f"CTX={int(ctx_try):,} spilled off GPU ({offload_note}); stepping down...")
            except Exception as e:
                log(f"CTX={int(ctx_try):,} MTP={'ON' if mtp_try else 'OFF'} failed ({e}); stepping down...")

        if not chosen and best_fallback is not None:
            chosen = best_fallback
            ctx_c, kv_c, b_c, ub_c, mtp_c, alias_c, free_c, _ = chosen
            start_llama_server(ctx_c, kv_c, b_c, ub_c, alias_c, use_mtp=mtp_c)
            log(f"WARNING: Tight VRAM ({free_c} MiB free < {MIN_FREE_VRAM_MIB} MiB target).")

        if not chosen:
            raise RuntimeError("Could not fit Qwen4-35B-A3B at 100% GPU.\n" + tail_log("/tmp/llama_server.log", 25))

        ctx_c, kv_c, b_c, ub_c, mtp_c, served_model, _, offload_note = chosen
        RUNTIME.update({
            "chosen_ctx": int(ctx_c),
            "chosen_kv": kv_c,
            "chosen_b": b_c,
            "chosen_ub": ub_c,
            "chosen_mtp": mtp_c,
            "served_model": served_model,
            "think_model": f"{served_model}-think",
            "offload_note": offload_note,
        })

        set_phase(f"Running smoke test on {served_model}...")
        RUNTIME["smoke_result"] = smoke_test_tool_and_think(served_model)

        RUNTIME["ready"] = True
        RUNTIME["phase"] = "ready"

        gn, u_mb, min_f_mb, tot_f_mb, t_mb, _ = gpu_vram_info()
        print("\n" + "=" * 72, flush=True)
        print(f"READY ON SALADCLOUD ({HF_REPO} :: {os.path.basename(RUNTIME['gguf_path'])})", flush=True)
        print(f"GPU         : {gn} ({u_mb}/{t_mb} MiB used | {tot_f_mb} MiB free) | {offload_note}", flush=True)
        print(f"Config      : CTX={RUNTIME['chosen_ctx']:,} | KV={kv_c} | -b {b_c} | MTP={'ON' if mtp_c else 'OFF'} | RepairLoRA={'ON' if lora_path else 'OFF'}", flush=True)
        print(f"Loop Fix    : Loopguard={'ON' if RUNTIME['loopguard_tpl_path'] else 'OFF'} | ThinkCap={THINK_HARD_BUDGET} | Breaker={'ON' if ENABLE_LOOP_BREAKER else 'OFF'}", flush=True)
        print(f"Smoke Test  : {RUNTIME['smoke_result']}", flush=True)
        print(f"Model #1    : {RUNTIME['served_model']} (FAST / No-Think)", flush=True)
        print(f"Model #2    : {RUNTIME['think_model']} (Capped Think {THINK_HARD_BUDGET} toks)", flush=True)
        print(f"API Auth    : {'Bearer <API_KEY env>' if API_KEY else 'OPEN (set API_KEY env to protect /v1/*)'}", flush=True)
        if ENABLE_WORKSPACE_MCP:
            print(f"MCP Endpoint: POST /mcp | Browser: {BROWSER_STATUS_NOTE}", flush=True)
            print(f"MCP Header  : Authorization: Bearer {MCP_TOKEN}", flush=True)
        print("=" * 72 + "\n", flush=True)

        # Watchdog loop: keep llama-server alive until SIGTERM/SIGINT
        while not stop_event.is_set():
            if llama_proc is None or llama_proc.poll() is not None:
                log("llama-server exited unexpectedly; restarting...")
                reset_llama_slot()
            stop_event.wait(timeout=2.0)

    finally:
        RUNTIME["ready"] = False
        browser_worker.stop()
        if llama_proc is not None:
            try:
                llama_proc.terminate()
                llama_proc.wait(timeout=5)
            except Exception:
                try:
                    llama_proc.kill()
                except Exception:
                    pass
        try:
            proxy_server.shutdown()
            proxy_server.server_close()
        except Exception:
            pass
        log("Shutdown complete.")


if __name__ == "__main__":
    bootstrap_and_run()