#!/usr/bin/env python3
"""salad_server_glm.py — Auto-tuned GLM-4.7-Flash + Streamable HTTP /mcp for SaladCloud.

Detects the active RTX GPU tier (RTX 5090 32 GB, RTX 3090 24 GB, or 48 GB+) via nvidia-smi
and configures context ladder, VRAM margin, and default GGUF variant automatically.
Serves OpenAI-compatible /v1 (fast + -think aliases) with SSE keepalives and capped /mcp tools.
"""

import asyncio
import hmac
import json
import os
import shutil
import subprocess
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
# Configuration (via SaladCloud Environment Variables)
# ==============================================================================
HOST = os.getenv("HOST", "::")
PORT = int(os.getenv("PORT", "8080"))
INTERNAL_LLAMA_PORT = int(os.getenv("INTERNAL_LLAMA_PORT", "8081"))

API_KEY = os.getenv("API_KEY", "").strip()
MCP_TOKEN = os.getenv("MCP_TOKEN", "").strip()

HF_REPO = os.getenv("HF_REPO", "unsloth/GLM-4.7-Flash-GGUF").strip()
# "auto" selects a safe quant per detected GPU tier (or pin UD-Q4_K_XL / UD-Q5_K_XL explicitly)
RAW_VARIANT = os.getenv("VARIANT", "auto").strip()
AUTO_Q5_ON_32GB = os.getenv("AUTO_Q5_ON_32GB", "0").strip() == "1"

SERVED_MODEL = os.getenv("MODEL_ALIAS", "glm-4.7-flash").strip()
THINK_MODEL = f"{SERVED_MODEL}-think"

MODEL_CACHE_DIR = Path(os.getenv("MODEL_CACHE_DIR", "/tmp/models"))
WORKSPACE_DIR = Path(os.getenv("WORKSPACE_DIR", "/workspace"))
LLAMA_LOG_PATH = Path("/tmp/llama_server.log")

# Auto-reallocate slow residential nodes (under 15 MB/s after 35s warmup)
AUTO_REALLOCATE = os.getenv("AUTO_REALLOCATE", "1").strip() == "1"
MIN_DOWNLOAD_MBPS = float(os.getenv("MIN_DOWNLOAD_MBPS", "15.0"))

# SSE keepalive pings (also accepts legacy KEEPALIVE_INTERVAL name) and MCP output caps
SSE_KEEPALIVE_SEC = float(
    os.getenv("SSE_KEEPALIVE_SEC") or os.getenv("KEEPALIVE_INTERVAL") or "15.0"
)
MCP_MAX_OUTPUT_CHARS = max(512, int(os.getenv("MCP_MAX_OUTPUT_CHARS", "12000")))
MCP_MAX_LIST_ENTRIES = max(10, int(os.getenv("MCP_MAX_LIST_ENTRIES", "200")))

# Optional overrides (leave unset to use auto-detected GPU profile defaults)
_RAW_CTX = os.getenv("CTX_CANDIDATES", "").strip()
CTX_OVERRIDE: Optional[List[int]] = (
    [int(x.strip()) for x in _RAW_CTX.split(",") if x.strip()]
    if _RAW_CTX
    else None
)
_RAW_MIN_FREE = os.getenv("MIN_FREE_VRAM_MIB", "").strip()
MIN_FREE_OVERRIDE: Optional[int] = int(_RAW_MIN_FREE) if _RAW_MIN_FREE else None

# Optional KV cache quant (leave unset for llama.cpp default f16 with MLA)
KV_CACHE_TYPE = os.getenv("KV_CACHE_TYPE", "").strip()

RUNTIME: Dict[str, Any] = {
    "ready": False,
    "phase": "initializing",
    "error": None,
    "gpu_name": None,
    "vram_total_mib": 0,
    "gpu_profile": None,
    "variant": None,
    "gguf_path": None,
    "chosen_ctx": None,
    "served_model": SERVED_MODEL,
    "think_model": THINK_MODEL,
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


def tail_file(path: Path, lines: int = 30) -> str:
    if not path.exists():
        return "(no log file)"
    try:
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(content[-lines:])
    except Exception as e:
        return f"(failed to read log: {e})"


# ==============================================================================
# GPU Detection, Profiles & SaladCloud Helpers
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


def select_gpu_profile(gpu_name: str, total_mib: int) -> Dict[str, Any]:
    """Selects context ladder, safety margin, and default quant for the detected GPU."""
    low = gpu_name.lower()

    if total_mib >= 44000:
        return {
            "profile": "gpu-48gb+",
            "ctx_candidates": [131072, 98304, 65536, 32768],
            "default_variant": "UD-Q5_K_XL",
            "min_free_vram_mib": 1200,
        }

    if "5090" in low or (28000 <= total_mib < 44000):
        return {
            "profile": "rtx-5090-32gb",
            "ctx_candidates": [98304, 65536, 49152, 32768],
            "default_variant": "UD-Q5_K_XL" if AUTO_Q5_ON_32GB else "UD-Q4_K_XL",
            "min_free_vram_mib": 900,
        }

    if (0 < total_mib < 28000) or any(tag in low for tag in ("3090", "4090", "a5000")):
        return {
            "profile": "rtx-3090-24gb",
            "ctx_candidates": [65536, 49152, 32768],
            "default_variant": "UD-Q4_K_XL",
            "min_free_vram_mib": 900,
        }

    return {
        "profile": "unknown-safe",
        "ctx_candidates": [65536, 32768],
        "default_variant": "UD-Q4_K_XL",
        "min_free_vram_mib": 900,
    }


def trigger_salad_reallocate(reason: str) -> None:
    """Calls SaladCloud IMDS to drop a slow node and assign a new host."""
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
# Hugging Face Download with Speed Watchdog
# ==============================================================================
def resolve_hf_gguf_url(repo_id: str, variant: str) -> Tuple[str, str, int]:
    """Finds the matching single-file .gguf in HF_REPO."""
    api_url = f"https://huggingface.co/api/models/{repo_id}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "salad-glm-server/1.2"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        meta = json.loads(resp.read().decode("utf-8"))

    siblings = meta.get("siblings", [])
    ggufs = [
        s["rfilename"]
        for s in siblings
        if s.get("rfilename", "").endswith(".gguf") and "mmproj" not in s["rfilename"].lower()
    ]
    if not ggufs:
        raise RuntimeError(f"No .gguf files found in {repo_id}")

    matched = [f for f in ggufs if variant.lower() in f.lower()]
    if not matched:
        log(f"WARNING: Variant '{variant}' not matched; falling back to first GGUF in repo.")
        target = sorted(ggufs)[0]
    else:
        target = sorted(matched)[0]

    if "-00001-of-" in target:
        raise RuntimeError(
            f"Matched split GGUF '{target}'. Pick a single-file quant like UD-Q4_K_XL or UD-Q5_K_XL."
        )

    dl_url = f"https://huggingface.co/{repo_id}/resolve/main/{target}"
    size_bytes = 0
    try:
        head_req = urllib.request.Request(
            dl_url, method="HEAD", headers={"User-Agent": "salad-glm-server/1.2"}
        )
        with urllib.request.urlopen(head_req, timeout=20) as hresp:
            size_bytes = int(hresp.headers.get("Content-Length", "0"))
    except Exception:
        pass

    return target, dl_url, size_bytes


def download_gguf_with_watchdog(repo_id: str, variant: str, cache_dir: Path) -> Path:
    filename, url, total_bytes = resolve_hf_gguf_url(repo_id, variant)
    dest = cache_dir / os.path.basename(filename)
    tmp_dest = cache_dir / (os.path.basename(filename) + ".part")

    if dest.exists() and total_bytes > 0 and dest.stat().st_size == total_bytes:
        log(f"Using cached GGUF: {dest} ({total_bytes / 1e9:.2f} GB)")
        return dest

    set_phase(f"Downloading {os.path.basename(filename)} ({total_bytes / 1e9:.2f} GB)...")
    req = urllib.request.Request(url, headers={"User-Agent": "salad-glm-server/1.2"})
    start_ts = time.time()
    last_log_ts = start_ts
    downloaded = 0
    chunk_size = 8 * 1024 * 1024  # 8 MB chunks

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
                    f"Downloading [GGUF]: {pct:5.1f}% | "
                    f"{downloaded / 1e9:.2f}/{total_bytes / 1e9:.2f} GB | {mb_s:.1f} MB/s"
                )
                last_log_ts = now

                nearly_done = total_bytes > 0 and downloaded >= total_bytes * 0.90
                if (
                    AUTO_REALLOCATE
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
    log(f"Download complete in {total_elapsed:.1f}s (avg {avg_mb_s:.1f} MB/s)")
    return dest


# ==============================================================================
# llama-server Launcher & VRAM Probing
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


def start_llama_server(gguf_path: Path, ctx_size: int) -> None:
    stop_llama_server()
    llama_bin = find_llama_server_bin()
    log_fh = open(LLAMA_LOG_PATH, "w", encoding="utf-8")
    RUNTIME["llama_log_fh"] = log_fh

    cmd = [
        llama_bin,
        "-m", str(gguf_path),
        "--alias", SERVED_MODEL,
        "--host", "127.0.0.1",
        "--port", str(INTERNAL_LLAMA_PORT),
        "-ngl", "99",
        "-c", str(ctx_size),
        "--flash-attn", "on",
        "--jinja",
        "-b", "2048",
        "-ub", "512",
        "--parallel", "1",
    ]
    if KV_CACHE_TYPE:
        cmd.extend(["--cache-type-k", KV_CACHE_TYPE, "--cache-type-v", KV_CACHE_TYPE])

    log(f"Launching llama-server (CTX={ctx_size:,}): {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
    RUNTIME["llama_proc"] = proc

    health_url = f"http://127.0.0.1:{INTERNAL_LLAMA_PORT}/health"
    deadline = time.time() + 180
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
        profile = select_gpu_profile(gpu_name, total_mib)

        candidates = list(CTX_OVERRIDE) if CTX_OVERRIDE else list(profile["ctx_candidates"])
        min_free_mib = (
            MIN_FREE_OVERRIDE if MIN_FREE_OVERRIDE is not None else int(profile["min_free_vram_mib"])
        )
        effective_variant = (
            profile["default_variant"]
            if (not RAW_VARIANT or RAW_VARIANT.lower() == "auto")
            else RAW_VARIANT
        )

        RUNTIME["gpu_name"] = gpu_name
        RUNTIME["vram_total_mib"] = total_mib
        RUNTIME["gpu_profile"] = profile["profile"]
        RUNTIME["variant"] = effective_variant

        log(
            f"Detected GPU: {gpu_name} | used={used_mib} MiB free={free_mib} MiB total={total_mib} MiB"
        )
        log(
            f"Selected profile={profile['profile']} | variant={effective_variant} | "
            f"ctx_ladder={candidates} | min_free_vram={min_free_mib} MiB"
        )

        gguf_path = download_gguf_with_watchdog(HF_REPO, effective_variant, MODEL_CACHE_DIR)
        RUNTIME["gguf_path"] = str(gguf_path)

        last_err: Optional[Exception] = None
        for idx, ctx in enumerate(candidates):
            set_phase(f"Loading {effective_variant} ({profile['profile']}) with CTX={ctx:,}...")
            try:
                start_llama_server(gguf_path, ctx)
                _, post_used, post_free, post_total = gpu_vram_info()
                log(
                    f"llama-server healthy at CTX={ctx:,} | "
                    f"used={post_used} MiB free={post_free} MiB total={post_total} MiB"
                )
                if post_total > 0 and idx < len(candidates) - 1 and post_free < min_free_mib:
                    log(
                        f"Free VRAM ({post_free} MiB) below safety margin "
                        f"({min_free_mib} MiB); stepping down context..."
                    )
                    stop_llama_server()
                    continue

                RUNTIME["chosen_ctx"] = ctx
                RUNTIME["ready"] = True
                set_phase("ready")
                return
            except Exception as e:
                last_err = e
                log(f"CTX={ctx:,} failed: {e}")

        raise RuntimeError(f"All context sizes failed. Last error: {last_err}")
    except Exception as e:
        RUNTIME["ready"] = False
        RUNTIME["error"] = str(e)
        set_phase("failed")
        log(f"BOOTSTRAP FAILED: {e}")


# ==============================================================================
# Streamable HTTP MCP Tool Definitions & Execution (/mcp)
# ==============================================================================
MCP_TOOLS = [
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
                "cwd": {"type": "string", "description": "Working directory (defaults to /workspace)"},
                "timeout": {"type": "integer", "description": "Timeout in seconds (default 60, max 300)"},
            },
            "required": ["command"],
        },
    },
    {
        "name": "read_file",
        "description": (
            "Read text content from a file in the container "
            f"(default and max {MCP_MAX_OUTPUT_CHARS:,} chars per call; use offset to paginate)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to file"},
                "offset": {"type": "integer", "description": "Starting character offset (default 0)"},
                "max_chars": {
                    "type": "integer",
                    "description": f"Maximum characters to read (default/max {MCP_MAX_OUTPUT_CHARS:,})",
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
                "path": {"type": "string", "description": "Directory path (default /workspace)"},
            },
        },
    },
]


def _resolve_path(raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (WORKSPACE_DIR / p)


def _truncate_head_tail(text: str, limit: int, hint: str) -> str:
    """Truncates text to at most limit chars while preserving both start and end."""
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
    """Runs a tool synchronously; returns (output_text, is_error)."""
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
            body = _truncate_head_tail(body, body_limit, "narrow output with head, tail, grep, or sed")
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
            return _truncate_head_tail(output, MCP_MAX_OUTPUT_CHARS, "filter with ls/find via run_command"), False
        except Exception as e:
            return f"[error] {e}", True

    return f"[error] Unknown tool: {name}", True


# ==============================================================================
# FastAPI App (/health, /v1/* proxy with fast & -think aliases, /mcp)
# ==============================================================================
@asynccontextmanager
async def lifespan(_app: FastAPI):
    log(
        f"Config: keepalive={SSE_KEEPALIVE_SEC:.1f}s | "
        f"mcp_max_chars={MCP_MAX_OUTPUT_CHARS} | mcp_max_list_entries={MCP_MAX_LIST_ENTRIES}"
    )
    thread = threading.Thread(target=bootstrap_worker, daemon=True)
    thread.start()
    yield
    stop_llama_server()


app = FastAPI(title="SaladCloud GLM-4.7-Flash + MCP Gateway", lifespan=lifespan)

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
            "service": "salad-glm-mcp",
            "ready": RUNTIME["ready"],
            "phase": RUNTIME["phase"],
            "gpu_profile": RUNTIME["gpu_profile"],
            "gpu_name": RUNTIME["gpu_name"],
            "vram_total_mib": RUNTIME["vram_total_mib"],
            "variant": RUNTIME["variant"],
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
            "vram_total_mib": RUNTIME["vram_total_mib"],
            "variant": RUNTIME["variant"],
            "model": RUNTIME["served_model"],
            "think_model": RUNTIME["think_model"],
            "ctx": RUNTIME["chosen_ctx"],
        },
    )


@app.get("/.well-known/{_path:path}")
async def well_known_not_found(_path: str) -> JSONResponse:
    # Prevents MCP clients using static Bearer tokens from looping on OAuth discovery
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
                {"id": RUNTIME["served_model"], "object": "model", "created": now, "owned_by": "salad-glm"},
                {"id": RUNTIME["think_model"], "object": "model", "created": now, "owned_by": "salad-glm"},
            ],
        }
    )


@app.post("/v1/chat/completions")
async def chat_completions(request: Request, authorization: Optional[str] = Header(default=None)):
    verify_api_auth(authorization)
    if not RUNTIME["ready"]:
        raise HTTPException(status_code=503, detail=f"Model still loading: {RUNTIME['phase']}")

    body = await request.json()
    requested_model = str(body.get("model", ""))
    use_think = requested_model.endswith("-think")

    # Route both aliases to llama-server and toggle GLM-4.7-Flash thinking via chat_template_kwargs
    body["model"] = RUNTIME["served_model"]
    ctk = dict(body.get("chat_template_kwargs") or {})
    ctk.setdefault("enable_thinking", use_think)
    body["chat_template_kwargs"] = ctk

    upstream_url = f"http://127.0.0.1:{INTERNAL_LLAMA_PORT}/v1/chat/completions"
    stream = bool(body.get("stream", False))
    timeout = httpx.Timeout(connect=10.0, read=600.0, write=60.0, pool=10.0)

    if not stream:
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(upstream_url, json=body)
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

        async def pump() -> None:
            resp: Optional[httpx.Response] = None
            try:
                req = client.build_request("POST", upstream_url, json=body)
                resp = await client.send(req, stream=True)
                if resp.status_code != 200:
                    err_bytes = await resp.aread()
                    err_text = err_bytes.decode("utf-8", errors="replace")[:2000]
                    log(f"Upstream llama-server HTTP {resp.status_code}: {err_text}")
                    try:
                        err_obj = json.loads(err_text)
                        err_payload = (
                            err_obj
                            if isinstance(err_obj, dict) and "error" in err_obj
                            else {"error": {"message": err_text, "code": resp.status_code}}
                        )
                    except Exception:
                        err_payload = {
                            "error": {
                                "message": err_text or f"Upstream HTTP {resp.status_code}",
                                "code": resp.status_code,
                            }
                        }
                    await queue.put(f"data: {json.dumps(err_payload)}\n\n".encode("utf-8"))
                    await queue.put(b"data: [DONE]\n\n")
                    return

                # Buffer complete SSE events so keepalive comments never split a data: line
                event_lines: List[str] = []
                async for line in resp.aiter_lines():
                    if line == "":
                        if event_lines:
                            frame = ("\n".join(event_lines) + "\n\n").encode("utf-8")
                            await queue.put(frame)
                            event_lines.clear()
                    else:
                        event_lines.append(line)
                if event_lines:
                    frame = ("\n".join(event_lines) + "\n\n").encode("utf-8")
                    await queue.put(frame)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log(f"Upstream llama-server stream error: {e}")
                err_payload = {
                    "error": {
                        "message": f"Upstream llama-server error: {e}",
                        "type": "upstream_error",
                    }
                }
                await queue.put(f"data: {json.dumps(err_payload)}\n\n".encode("utf-8"))
                await queue.put(b"data: [DONE]\n\n")
            finally:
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
    """Handles a single JSON-RPC 2.0 MCP message; returns (response_or_none, session_id)."""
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
                    "serverInfo": {"name": "salad-glm-mcp", "version": "1.2.0"},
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
