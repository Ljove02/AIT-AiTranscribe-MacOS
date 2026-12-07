"""
App-model worker. Runs inside the app's nemo-venv.

Imports the real backend (backend/server.py) and goes through the same
load_asr_model() / transcribe_audio() path the app uses, so Parakeet and
Whisper are measured exactly as the app runs them (Parakeet on CPU with
greedy_batch, Whisper through whisper-cli with `-l auto`).

Prints one line `RESULT {json}` on stdout. Everything else goes to stderr.
"""

import argparse
import contextlib
import json
import os
import sys
import time
import wave
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2] / "backend"


def wav_seconds(path):
    with contextlib.closing(wave.open(path)) as w:
        return w.getnframes() / float(w.getframerate())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="app model id, e.g. parakeet-v2")
    p.add_argument("--audio", action="append", required=True)
    args = p.parse_args()

    # The backend prints a lot; keep stdout clean for the RESULT line.
    real_stdout = sys.stdout
    sys.stdout = sys.stderr

    sys.path.insert(0, str(BACKEND))
    os.chdir(BACKEND)
    import server  # noqa: E402  (the app's own backend module)

    t0 = time.time()
    server.load_asr_model(args.model)
    load_s = time.time() - t0

    # Warm-up on the first file (the app keeps Parakeet warm between dictations).
    # whisper-cli reloads the model on every call in the app too, so no warm-up there.
    warmup_s = 0.0
    if server.current_model_type == "nemo":
        t0 = time.time()
        server.transcribe_audio(args.audio[0])
        warmup_s = time.time() - t0

    results = []
    for path in args.audio:
        t0 = time.time()
        text, _ = server.transcribe_audio(path)
        infer_s = time.time() - t0
        results.append({"audio": path, "text": (text or "").strip(),
                        "infer_s": infer_s, "audio_s": wav_seconds(path)})

    sys.stdout = real_stdout
    print("RESULT " + json.dumps({
        "model": args.model, "device": server.model_device or "whisper-cli (Metal)",
        "load_s": load_s, "warmup_s": warmup_s, "results": results,
        "settings": {"path": "backend/server.py load_asr_model + transcribe_audio"},
    }), flush=True)


if __name__ == "__main__":
    main()
