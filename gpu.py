"""GPU coordination for a 4 GB VRAM card, with Whisper having priority.

* `register_cuda_dlls()` (run at import) makes the pip-installed NVIDIA
  runtime wheels (nvidia-cublas-cu12, nvidia-cuda-runtime-cu12, ...) visible
  to CTranslate2 on Windows, so faster-whisper can run on CUDA.

* `gpu_priority_section(name)` wraps a CUDA audio stage (Whisper). It has
  priority over Companion chat:
    1. it marks the GPU as busy, so new chat requests queue (briefly),
    2. if free VRAM is below BIONIC_MIN_FREE_VRAM_MB (default 1024), it
       unloads Ollama models (keep_alive: 0) and waits for the VRAM to free,
    3. it yields True (run on CUDA) or False (VRAM never freed: run on CPU),
    4. on exit it releases the GPU at once and wakes queued chat requests, so
       Ollama reloads for the next question.

* `ollama_section()` wraps every Ollama request. While a CUDA audio stage is
  running it waits up to BIONIC_CHAT_QUEUE_S (default 10 s) and then raises
  `GPUBusy` rather than overcommitting VRAM.

CPU stages never touch any of this.
"""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_TIMEOUT = float(os.environ.get("OLLAMA_TIMEOUT", "90"))
MIN_FREE_VRAM_MB = int(os.environ.get("BIONIC_MIN_FREE_VRAM_MB", "1024"))
CHAT_QUEUE_S = float(os.environ.get("BIONIC_CHAT_QUEUE_S", "10"))
# How long a GPU stage waits (in total) for in-flight chat requests and for
# VRAM to free up before the job settles on the CPU instead.
GPU_WAIT_S = float(os.environ.get("BIONIC_GPU_WAIT_S", "3"))


def log(msg: str) -> None:
    print(f"[gpu] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# CUDA DLLs from pip wheels (Windows)
# --------------------------------------------------------------------------- #
_dll_handles: list = []  # keep add_dll_directory handles alive
CUDA_DLL_DIRS: list[str] = []


def register_cuda_dlls() -> list[str]:
    """Add every `site-packages/nvidia/*/bin` folder to the DLL search path.

    `os.add_dll_directory` covers ctypes / LoadLibraryEx callers; prepending
    to PATH also covers libraries (like CTranslate2) that call LoadLibrary
    without search flags.
    """
    if os.name != "nt" or CUDA_DLL_DIRS:
        return CUDA_DLL_DIRS
    roots: list[Path] = []
    try:
        import importlib.util

        spec = importlib.util.find_spec("nvidia")
        if spec and spec.submodule_search_locations:
            roots += [Path(p) for p in spec.submodule_search_locations]
    except Exception:
        pass
    roots += [Path(p) / "nvidia" for p in sys.path if p]
    candidates: list[Path] = []
    for root in roots:
        if root.is_dir():
            candidates += sorted(root.glob("*/bin"))
    # Extra folders from the user (';'-separated), e.g. a CUDA toolkit bin dir.
    candidates += [Path(p) for p in os.environ.get("BIONIC_CUDA_DLL_DIRS", "").split(os.pathsep) if p]

    def has_cublas(dirs: list[Path]) -> bool:
        return any((d / "cublas64_12.dll").exists() for d in dirs)

    if not has_cublas(candidates):
        # Fallback: Ollama for Windows ships the CUDA 12 runtime (cuBLAS, cudart).
        local = Path(os.environ.get("LOCALAPPDATA", ""))
        for d in (local / "Programs" / "Ollama" / "lib" / "ollama" / "cuda_v12",
                  Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Ollama" / "lib" / "ollama" / "cuda_v12"):
            if (d / "cublas64_12.dll").exists():
                candidates.append(d)
                break

    seen: set[str] = set()
    for bin_dir in candidates:
        if not bin_dir.is_dir():
            continue
        key = str(bin_dir.resolve()).lower()
        if key in seen or not any(bin_dir.glob("*.dll")):
            continue
        seen.add(key)
        try:
            _dll_handles.append(os.add_dll_directory(str(bin_dir)))
        except OSError:
            continue
        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
        CUDA_DLL_DIRS.append(str(bin_dir))
    if CUDA_DLL_DIRS:
        log("registered CUDA DLL dirs: " + ", ".join(CUDA_DLL_DIRS))
    return CUDA_DLL_DIRS


register_cuda_dlls()


# --------------------------------------------------------------------------- #
# VRAM helpers
# --------------------------------------------------------------------------- #
def free_vram_mb() -> int | None:
    """Free VRAM on GPU 0 in MiB (via nvidia-smi; torch here is a CPU build)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", "0"],
            capture_output=True, text=True, timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


def free_cuda() -> None:
    """Run the garbage collector and release cached CUDA memory (torch, if CUDA)."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass


def loaded_ollama_models(timeout: float = 5.0) -> list[str]:
    try:
        r = requests.get(f"{OLLAMA_URL}/api/ps", timeout=timeout)
        r.raise_for_status()
        return [m.get("name") or m.get("model") for m in r.json().get("models", []) if m.get("name") or m.get("model")]
    except Exception:
        return []


def unload_ollama_models(timeout: float = 10.0) -> list[str]:
    """Ask Ollama to evict every loaded model from VRAM (keep_alive: 0)."""
    unloaded: list[str] = []
    for name in loaded_ollama_models(timeout):
        try:
            requests.post(f"{OLLAMA_URL}/api/generate", json={"model": name, "keep_alive": 0}, timeout=timeout)
            unloaded.append(name)
        except Exception:
            pass
    return unloaded


# --------------------------------------------------------------------------- #
# Arbitration
# --------------------------------------------------------------------------- #
class GPUBusy(RuntimeError):
    """Raised when a chat request can't get the GPU within its queue window."""


_GPU_STAGE_LOCK = threading.Lock()      # one CUDA audio stage at a time
_cond = threading.Condition()
_gpu_stage: str | None = None           # name of the running CUDA stage, if any
_gpu_owner: int | None = None           # thread ident holding the stage
_ollama_users = 0


def gpu_stage() -> str | None:
    return _gpu_stage


@contextmanager
def gpu_priority_section(name: str, min_free_mb: int = MIN_FREE_VRAM_MB, progress=None):
    """Exclusive, priority GPU access for an audio stage.

    Yields True if the stage should run on CUDA, False if VRAM could not be
    freed (the caller should then run on the CPU).
    """
    global _gpu_stage, _gpu_owner
    # `note` is the job's progress hook; calling it is also a cancel checkpoint.
    note = progress or (lambda msg: None)
    deadline = time.time() + GPU_WAIT_S  # one budget for the whole decision
    # Bounded: if a stuck (abandoned) stage still holds the GPU, use the CPU.
    if not _GPU_STAGE_LOCK.acquire(timeout=GPU_WAIT_S):
        log(f"{name}: GPU still held by an abandoned stage; using CPU")
        yield False
        return
    try:
        with _cond:
            _gpu_stage, _gpu_owner = name, threading.get_ident()  # new chat requests now queue
        try:
            # Let a chat that is already generating finish (bounded, cancellable).
            while True:
                with _cond:
                    if not _ollama_users or time.time() >= deadline:
                        break
                    _cond.wait(timeout=0.5)
                note("waiting for chat to finish")
            free = free_vram_mb()
            if free is not None and free < min_free_mb:
                note("freeing VRAM (unloading Ollama)")
                models = unload_ollama_models(timeout=2.0)
                log(f"{name}: {free} MiB free < {min_free_mb} MiB, unloaded Ollama {models or '(nothing loaded)'}")
                while time.time() < deadline:
                    time.sleep(0.5)
                    note("freeing VRAM (unloading Ollama)")
                    free = free_vram_mb()
                    if free is None or free >= min_free_mb:
                        break
            granted = free is None or free >= min_free_mb
            log(f"{name}: {'GPU granted' if granted else 'not enough VRAM, using CPU'} "
                f"({free if free is not None else '?'} MiB free)")
            yield granted
        finally:
            free_cuda()
            with _cond:
                if _gpu_owner == threading.get_ident():
                    _gpu_stage, _gpu_owner = None, None
                _cond.notify_all()  # wake queued chat requests immediately
    finally:
        _GPU_STAGE_LOCK.release()


def abandon_gpu_stage(thread_ident: int) -> bool:
    """A force-cancelled worker is stuck: stop making chat wait for it.

    The stuck thread keeps the stage lock (so no second CUDA stage starts
    next to it; later jobs use the CPU) until it finally returns."""
    global _gpu_stage, _gpu_owner
    with _cond:
        if _gpu_owner == thread_ident:
            log(f"{_gpu_stage}: abandoned by a cancelled job; chat no longer waits for it")
            _gpu_stage, _gpu_owner = None, None
            _cond.notify_all()
            return True
    return False


@contextmanager
def ollama_section(queue_s: float = CHAT_QUEUE_S):
    """Mark an Ollama request in flight; queue briefly behind a CUDA audio stage."""
    global _ollama_users
    with _cond:
        if _gpu_stage is not None:
            log(f"chat queued behind {_gpu_stage} (max {queue_s:.0f} s)")
            if not _cond.wait_for(lambda: _gpu_stage is None, timeout=queue_s):
                raise GPUBusy(
                    f"{_gpu_stage} is using the GPU right now. Ask again in a few seconds; "
                    "alignment runs in a short burst.")
        _ollama_users += 1
    try:
        yield
    finally:
        with _cond:
            _ollama_users -= 1
            _cond.notify_all()


# Backwards-compatible name used for Kokoro (CPU here, so normally a no-op).
@contextmanager
def cuda_section(device: str, name: str = "Kokoro"):
    if device != "cuda":
        yield
        return
    with gpu_priority_section(name):
        yield
