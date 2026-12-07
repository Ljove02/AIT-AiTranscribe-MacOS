#!/usr/bin/env python3
"""
Cohere Transcribe runtime setup script.

Creates a dedicated virtual environment for Cohere Transcribe 2 (PyTorch +
a pinned transformers build) and emits JSON progress events for the Swift
frontend, one per line, in the same shape as setup_summary_venv.py.

Usage: python3 setup_cohere_venv.py /path/to/cohere-venv
"""

import json
import platform
import shutil
import subprocess
import sys
import venv
from pathlib import Path

MIN_PYTHON = (3, 12)
# scipy/numpy/torch pins ship arm64 wheels for 3.12-3.15 only
MAX_PYTHON = (3, 15)


def emit(step: str, progress: float, message: str, **extra):
    print(json.dumps({"step": step, "progress": progress, "message": message, **extra}), flush=True)


def fail(message: str, details: str | None = None):
    payload = {"step": "error", "progress": -1, "message": message}
    if details:
        payload["details"] = details[-4000:]
    print(json.dumps(payload), flush=True)


def check_environment() -> bool:
    if sys.platform != "darwin":
        fail("Cohere runtime requires macOS", f"Detected platform: {sys.platform}")
        return False
    machine = platform.machine().lower()
    if machine != "arm64":
        fail("Cohere runtime requires Apple Silicon and a native arm64 Python",
             f"Detected Python architecture: {machine}")
        return False
    return True


def create_venv(venv_path: Path) -> bool:
    emit("creating_venv", 0.05, f"Creating Cohere runtime at {venv_path}...")
    try:
        if venv_path.exists():
            shutil.rmtree(venv_path)
        venv.create(venv_path, with_pip=True)
        return True
    except Exception as exc:
        fail(f"Failed to create Cohere runtime: {exc}")
        return False


def run_pip(venv_path: Path, args: list[str], timeout: int) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(venv_path / "bin" / "python3"), "-m", "pip", *args],
        capture_output=True, text=True, timeout=timeout,
    )


def upgrade_pip(venv_path: Path) -> bool:
    emit("upgrading_pip", 0.1, "Upgrading pip...")
    try:
        result = run_pip(venv_path, ["install", "--upgrade", "pip"], 300)
        if result.returncode != 0:
            fail("Failed to upgrade pip", result.stderr)
            return False
        return True
    except Exception as exc:
        fail(f"Failed to upgrade pip: {exc}")
        return False


def install_requirements(venv_path: Path, requirements_path: Path) -> bool:
    packages = [
        line.strip() for line in requirements_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not packages:
        fail("No packages found in requirements-cohere.txt")
        return False

    total = len(packages)
    for index, package in enumerate(packages, start=1):
        name = package.split("@")[0].split("==")[0].strip()
        progress = 0.15 + 0.7 * ((index - 1) / total)
        emit("installing_packages", progress, f"Installing {name}... ({index}/{total})", package=name)
        try:
            result = run_pip(venv_path, ["install", package], 3600)
            if result.returncode != 0:
                fail(f"Failed to install {name}", result.stderr)
                return False
        except Exception as exc:
            fail(f"Failed to install {name}: {exc}")
            return False
    return True


def verify(venv_path: Path) -> bool:
    emit("verifying", 0.9, "Verifying Cohere runtime...")
    script = (
        "import torch, transformers, accelerate, soundfile, scipy; "
        "from transformers.models.auto.configuration_auto import CONFIG_MAPPING; "
        "assert 'cohere_asr_v2' in CONFIG_MAPPING, 'transformers build lacks Cohere Transcribe 2'; "
        "print('torch=' + torch.__version__); "
        "print('transformers=' + transformers.__version__); "
        "print('mps=' + str(torch.backends.mps.is_available()))"
    )
    try:
        result = subprocess.run(
            [str(venv_path / "bin" / "python3"), "-c", script],
            capture_output=True, text=True, timeout=300,
        )
    except Exception as exc:
        fail(f"Failed to verify Cohere runtime: {exc}")
        return False

    if result.returncode != 0:
        fail("Cohere runtime verification failed", result.stderr or result.stdout)
        return False

    versions = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    emit(
        "complete", 1.0, "Cohere runtime installed successfully",
        torch_version=versions.get("torch", "unknown"),
        transformers_version=versions.get("transformers", "unknown"),
        mps_available=versions.get("mps") == "True",
        venv_path=str(venv_path),
    )
    return True


def main():
    if len(sys.argv) < 2:
        fail("Usage: python3 setup_cohere_venv.py /path/to/venv")
        sys.exit(1)

    venv_path = Path(sys.argv[1]).expanduser().resolve()
    requirements_path = Path(__file__).parent / "requirements-cohere.txt"
    if not requirements_path.exists():
        fail(f"requirements-cohere.txt not found at {requirements_path}")
        sys.exit(1)

    emit("checking_python", 0.0,
         f"Checking Python version... ({sys.version_info.major}.{sys.version_info.minor})")
    if not (MIN_PYTHON <= sys.version_info[:2] <= MAX_PYTHON):
        fail(f"Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}-{MAX_PYTHON[0]}.{MAX_PYTHON[1]} required for the Cohere runtime",
             f"Found Python {platform.python_version()}")
        sys.exit(1)
    if not check_environment():
        sys.exit(1)

    for step in (lambda: create_venv(venv_path),
                 lambda: upgrade_pip(venv_path),
                 lambda: install_requirements(venv_path, requirements_path),
                 lambda: verify(venv_path)):
        if not step():
            sys.exit(1)


if __name__ == "__main__":
    main()
