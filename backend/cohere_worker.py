#!/usr/bin/env python3
"""
Cohere Transcribe worker
========================

Runs inside the Cohere runtime (cohere-venv), never inside the main backend.
Cohere Transcribe 2 needs a transformers build that NeMo can't share, so the
backend keeps this as a separate long-lived process and talks to it over
stdin/stdout, one JSON object per line.

Modes
  serve     load one model, then answer transcription requests until stdin closes
  download  fetch a model into the Hugging Face cache and exit

Protocol (serve)
  worker -> {"event": "ready", "device": "mps", "dtype": "bfloat16", "load_s": 2.4}
  backend -> {"id": 1, "cmd": "transcribe", "path": "/tmp/a.wav",
              "language": "auto", "mode": "clean"}
  worker -> {"id": 1, "ok": true, "text": "...", "processing_time": 0.61, "audio_s": 10.0}
  backend -> {"cmd": "shutdown"}

stdout carries only protocol lines; every log line goes to stderr.
"""

import argparse
import json
import math
import os
import sys
import time

# Models we serve are already on disk; never phone home while transcribing.
DOWNLOAD_PATTERNS = [
    "*.json", "*.jinja", "model.safetensors", "alignment_tokenizer/*",
]

# Cohere's own guidance: language auto-detection is reliable from ~4 s up.
# Shorter clips in auto mode get this language instead.
SHORT_CLIP_SECONDS = 4.0
SHORT_CLIP_LANGUAGE = "en"


def log(*parts):
    print("[cohere-worker]", *parts, file=sys.stderr, flush=True)


def download(repo: str) -> int:
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo, allow_patterns=DOWNLOAD_PATTERNS)
    print(json.dumps({"event": "done", "path": path}), flush=True)
    return 0


def _load_model(model_cls, repo, dtype, device):
    """Load weights straight onto the device when accelerate is available.

    device_map streams each tensor to the GPU as it is read, which loads the 2B
    model about twice as fast as building it on the CPU and copying it over.
    Runtimes installed before accelerate was added fall back to the copy.
    """
    try:
        import accelerate  # noqa: F401
    except ImportError:
        log("accelerate not installed, loading on CPU then moving to", device)
        return model_cls.from_pretrained(repo, dtype=dtype).to(device).eval()
    return model_cls.from_pretrained(repo, dtype=dtype, device_map=device).eval()


def serve(repo: str, device_pref: str) -> int:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    # Keep stdout clean: libraries sometimes print. Protocol goes to the real one.
    protocol = sys.stdout
    sys.stdout = sys.stderr

    def send(obj):
        protocol.write(json.dumps(obj) + "\n")
        protocol.flush()

    try:
        import numpy as np
        import soundfile as sf
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        if device_pref == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        else:
            device = device_pref
        dtype = torch.bfloat16 if device == "mps" else torch.float32

        start = time.time()
        processor = AutoProcessor.from_pretrained(repo)
        model = _load_model(AutoModelForSpeechSeq2Seq, repo, dtype, device)
        load_s = time.time() - start
    except Exception as exc:  # report load failures through the protocol
        send({"event": "error", "message": f"{type(exc).__name__}: {exc}"})
        return 1

    def load_audio(path):
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if sr != 16000:
            from scipy.signal import resample_poly
            g = math.gcd(int(sr), 16000)
            audio = resample_poly(audio, 16000 // g, int(sr) // g).astype("float32")
        return audio

    def transcribe(audio, language, mode):
        inputs = processor.apply_transcription_request(
            audio, language=language, transcript_mode=mode
        )
        chunk_index = inputs.get("audio_chunk_index")
        inputs = inputs.to(device, dtype=dtype)
        with torch.inference_mode():
            out = model.generate(**inputs)
        kwargs = {"skip_special_tokens": True}
        if chunk_index is not None:
            kwargs["audio_chunk_index"] = chunk_index
        text = processor.decode(out, **kwargs)[0]
        if device == "mps":
            torch.mps.synchronize()
        return text.strip()

    # Warm-up so the first real dictation doesn't pay for kernel compilation.
    try:
        transcribe(np.zeros(16000, dtype=np.float32), SHORT_CLIP_LANGUAGE, "clean")
    except Exception as exc:
        log(f"warm-up failed (continuing): {exc}")

    log(f"loaded {repo} on {device} ({dtype}) in {load_s:.1f}s")
    send({"event": "ready", "device": device, "dtype": str(dtype).replace("torch.", ""),
          "load_s": round(load_s, 2)})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            log(f"ignoring malformed request: {line[:200]}")
            continue

        if req.get("cmd") == "shutdown":
            break
        if req.get("cmd") != "transcribe":
            send({"id": req.get("id"), "ok": False, "error": f"unknown cmd {req.get('cmd')!r}"})
            continue

        try:
            start = time.time()
            audio = load_audio(req["path"])
            audio_s = len(audio) / 16000
            if audio_s < 0.1:
                text = ""
            else:
                language = req.get("language") or "auto"
                if language == "auto":
                    language = SHORT_CLIP_LANGUAGE if audio_s < SHORT_CLIP_SECONDS else None
                text = transcribe(audio, language, req.get("mode") or "clean")
            send({"id": req.get("id"), "ok": True, "text": text,
                  "processing_time": time.time() - start, "audio_s": audio_s})
        except Exception as exc:
            log(f"transcription failed: {type(exc).__name__}: {exc}")
            send({"id": req.get("id"), "ok": False, "error": f"{type(exc).__name__}: {exc}"})

    log("shutting down")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["serve", "download"])
    parser.add_argument("--repo", required=True)
    parser.add_argument("--device", default="auto", help="auto | mps | cpu")
    args = parser.parse_args()

    if args.mode == "download":
        sys.exit(download(args.repo))
    sys.exit(serve(args.repo, args.device))


if __name__ == "__main__":
    main()
