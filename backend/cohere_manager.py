"""
Cohere Manager
==============

Everything the backend needs to run Cohere Transcribe 2 models:

- Runtime detection (cohere-venv, created by setup_cohere_venv.py)
- Hugging Face cache checks and downloads (done by the runtime's Python,
  because the PyInstaller backend may not carry a recent huggingface_hub)
- CohereWorker: a long-lived cohere_worker.py process that keeps the model
  in memory and transcribes over a JSON-lines pipe

Cohere Transcribe needs a transformers build NeMo can't share, which is why
none of this imports torch or transformers in the backend process itself.
"""

import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Generator, Optional

COHERE_RUNTIME_NAME = "cohere-venv"

# Transcription settings. "clean" drops fillers and false starts, which is what
# dictation wants; "auto" lets the model detect the language (see cohere_worker).
DEFAULT_LANGUAGE = "auto"
DEFAULT_TRANSCRIPT_MODE = "clean"

LOAD_TIMEOUT_SECONDS = 600
REQUEST_TIMEOUT_SECONDS = 1800


# ============================================================================
# PATHS
# ============================================================================

def get_app_support_dir() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "AiTranscribe"
    return Path.home() / ".aitranscribe"


def get_cohere_runtime_dir() -> Path:
    return get_app_support_dir() / COHERE_RUNTIME_NAME


def get_cohere_python_path() -> Path:
    return get_cohere_runtime_dir() / "bin" / "python3"


def _find_resource(filename: str) -> Optional[Path]:
    """Same lookup as summary_manager: next to this file, or next to the frozen binary."""
    for directory in (Path(__file__).resolve().parent, Path(sys.executable).resolve().parent):
        candidate = directory / filename
        if candidate.exists():
            return candidate
    return None


def get_cohere_worker_path() -> Optional[Path]:
    return _find_resource("cohere_worker.py")


def get_hf_hub_cache() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser()
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def get_repo_cache_dir(repo_id: str) -> Path:
    return get_hf_hub_cache() / f"models--{repo_id.replace('/', '--')}"


# ============================================================================
# RUNTIME STATUS
# ============================================================================

def is_runtime_installed() -> bool:
    """Cheap check used by /models: runtime Python and worker script both exist."""
    return get_cohere_python_path().exists() and get_cohere_worker_path() is not None


def get_runtime_status() -> dict:
    python_path = get_cohere_python_path()
    worker_path = get_cohere_worker_path()
    return {
        "installed": python_path.exists(),
        "ready": python_path.exists() and worker_path is not None,
        "venv_path": str(get_cohere_runtime_dir()),
        "python_path": str(python_path) if python_path.exists() else None,
        "worker_path": str(worker_path) if worker_path else None,
    }


# ============================================================================
# DOWNLOADS
# ============================================================================

_REQUIRED_FILES = ("config.json", "processor_config.json", "model.safetensors")


def get_downloaded_snapshot(repo_id: str) -> Optional[Path]:
    """Return a snapshot folder that has every file the worker needs, or None."""
    snapshots = get_repo_cache_dir(repo_id) / "snapshots"
    if not snapshots.is_dir():
        return None
    for snapshot in sorted(snapshots.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if all((snapshot / name).exists() for name in _REQUIRED_FILES):
            return snapshot
    return None


def is_repo_downloaded(repo_id: str) -> bool:
    return get_downloaded_snapshot(repo_id) is not None


def get_repo_size_mb(repo_id: str) -> Optional[int]:
    snapshot = get_downloaded_snapshot(repo_id)
    if snapshot is None:
        return None
    total = 0
    for path in snapshot.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size  # follows the snapshot symlinks
        except OSError:
            pass
    return int(total / (1024 * 1024))


def _bytes_on_disk(directory: Path) -> int:
    """Size of real files under the repo cache dir, partial downloads included."""
    total = 0
    if not directory.exists():
        return 0
    for root, _dirs, files in os.walk(directory):
        for name in files:
            path = Path(root) / name
            try:
                if not path.is_symlink():
                    total += path.stat().st_size
            except OSError:
                pass
    return total


def download_repo(repo_id: str, expected_mb: int) -> Generator[dict, None, None]:
    """Download through the runtime's Python, yielding the same events as other models."""
    if is_repo_downloaded(repo_id):
        yield {"status": "complete", "progress": 1.0, "downloaded_mb": expected_mb,
               "total_mb": expected_mb, "path": str(get_downloaded_snapshot(repo_id))}
        return

    worker = get_cohere_worker_path()
    python = get_cohere_python_path()
    if worker is None or not python.exists():
        yield {"status": "error", "message": "Cohere runtime is not installed. Install it from Models first."}
        return

    cache_dir = get_repo_cache_dir(repo_id)
    baseline = _bytes_on_disk(cache_dir)
    yield {"status": "downloading", "progress": 0.0, "downloaded_mb": 0, "total_mb": expected_mb}

    # Classic HTTP downloads write blobs/*.incomplete inside the repo folder, which is
    # what we measure for progress. Xet assembles files elsewhere and would make the
    # bar sit at 0% until the very end.
    env = {**os.environ, "HF_HUB_DISABLE_PROGRESS_BARS": "1", "HF_HUB_DISABLE_XET": "1"}
    env.pop("HF_HUB_OFFLINE", None)
    proc = subprocess.Popen(
        [str(python), str(worker), "download", "--repo", repo_id],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    stderr_tail: deque[str] = deque(maxlen=30)
    threading.Thread(target=lambda: [stderr_tail.append(l) for l in proc.stderr], daemon=True).start()

    last_mb = -1
    while proc.poll() is None:
        time.sleep(1.0)
        downloaded_mb = max(0, int((_bytes_on_disk(cache_dir) - baseline) / (1024 * 1024)))
        if downloaded_mb != last_mb:
            last_mb = downloaded_mb
            yield {"status": "downloading",
                   "progress": min(downloaded_mb / max(expected_mb, 1), 0.99),
                   "downloaded_mb": downloaded_mb, "total_mb": expected_mb}

    if proc.returncode != 0 or not is_repo_downloaded(repo_id):
        detail = "".join(stderr_tail).strip().splitlines()[-1:] or ["unknown error"]
        yield {"status": "error", "message": f"Download failed: {detail[0]}"}
        return

    yield {"status": "complete", "progress": 1.0, "downloaded_mb": expected_mb,
           "total_mb": expected_mb, "path": str(get_downloaded_snapshot(repo_id))}


# ============================================================================
# WORKER
# ============================================================================

_EOF = object()


class CohereWorker:
    """A cohere_worker.py process holding one model in memory."""

    def __init__(self, repo_id: str):
        self.repo_id = repo_id
        self.device: Optional[str] = None
        self.load_seconds: Optional[float] = None
        self._proc: Optional[subprocess.Popen] = None
        self._responses: "queue.Queue" = queue.Queue()
        self._stderr_tail: deque[str] = deque(maxlen=40)
        self._lock = threading.Lock()
        self._next_id = 0

    # -- lifecycle -----------------------------------------------------------

    def start(self):
        python = get_cohere_python_path()
        worker = get_cohere_worker_path()
        if not python.exists():
            raise FileNotFoundError("Cohere runtime is not installed. Install it from Models first.")
        if worker is None:
            raise FileNotFoundError("cohere_worker.py not found. The app bundle may be incomplete.")
        if not is_repo_downloaded(self.repo_id):
            raise FileNotFoundError(f"{self.repo_id} is not downloaded")

        self._proc = subprocess.Popen(
            [str(python), str(worker), "serve", "--repo", self.repo_id],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1,
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
        )
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

        event = self._next_message(LOAD_TIMEOUT_SECONDS, "loading the model")
        if event.get("event") != "ready":
            self.stop()
            raise RuntimeError(event.get("message") or f"Cohere worker failed to start: {event}")
        self.device = event.get("device")
        self.load_seconds = event.get("load_s")

    def stop(self):
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin:
                proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=5)
        except Exception:
            pass
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    @property
    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    # -- requests ------------------------------------------------------------

    def transcribe(self, audio_path: str, language: str = DEFAULT_LANGUAGE,
                   mode: str = DEFAULT_TRANSCRIPT_MODE) -> tuple[str, float]:
        with self._lock:
            if not self.is_alive:
                raise RuntimeError("Cohere worker is not running. Load the model again.\n" + self._tail())
            self._next_id += 1
            request_id = self._next_id
            start = time.time()
            self._proc.stdin.write(json.dumps({
                "id": request_id, "cmd": "transcribe", "path": audio_path,
                "language": language, "mode": mode,
            }) + "\n")
            self._proc.stdin.flush()

            while True:
                reply = self._next_message(REQUEST_TIMEOUT_SECONDS, "transcribing")
                if reply.get("id") == request_id:
                    break
            if not reply.get("ok"):
                raise RuntimeError(reply.get("error") or "Cohere transcription failed")
            return reply.get("text", ""), time.time() - start

    # -- plumbing ------------------------------------------------------------

    def _read_stdout(self):
        proc = self._proc
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                self._responses.put(json.loads(line))
            except json.JSONDecodeError:
                self._stderr_tail.append(line)
        self._responses.put(_EOF)

    def _read_stderr(self):
        proc = self._proc
        for line in proc.stderr:
            self._stderr_tail.append(line.rstrip())
            print(f"[cohere] {line.rstrip()}", flush=True)

    def _next_message(self, timeout: float, doing: str) -> dict:
        try:
            message = self._responses.get(timeout=timeout)
        except queue.Empty:
            self.stop()
            raise RuntimeError(f"Cohere worker timed out while {doing}")
        if message is _EOF:
            self._proc = None
            raise RuntimeError(f"Cohere worker exited while {doing}.\n{self._tail()}")
        return message

    def _tail(self) -> str:
        return "\n".join(list(self._stderr_tail)[-8:])
