"""
Cohere Transcribe 2 worker. Runs inside cohere-venv.

Loads one model once, transcribes every --audio file, and prints one line
`RESULT {json}` on stdout. Everything else goes to stderr.
"""

import argparse
import json
import sys
import time

MODELS = {
    "cohere-2b": "CohereLabs/cohere-transcribe-2.0",
    "cohere-nano": "CohereLabs/cohere-transcribe-2.0-nano",
}


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--audio", action="append", required=True)
    p.add_argument("--language", default="en", help="language code, or 'auto'")
    p.add_argument("--mode", default="verbatim", choices=["verbatim", "clean"])
    p.add_argument("--device", default="auto", help="auto | mps | cpu")
    args = p.parse_args()

    import numpy as np
    import soundfile as sf
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    if args.device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        device = args.device
    dtype = torch.bfloat16 if device == "mps" else torch.float32
    language = None if args.language == "auto" else args.language

    t0 = time.time()
    repo = MODELS[args.model]
    processor = AutoProcessor.from_pretrained(repo)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(repo, dtype=dtype).to(device).eval()
    load_s = time.time() - t0
    log(f"[{args.model}] loaded on {device} ({dtype}) in {load_s:.1f}s")

    def load_16k_mono(path):
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if sr != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        return audio

    def transcribe(audio):
        inputs = processor.apply_transcription_request(
            audio, language=language, transcript_mode=args.mode
        )
        chunk_index = inputs.get("audio_chunk_index")
        inputs = inputs.to(device, dtype=dtype)
        with torch.inference_mode():
            out = model.generate(**inputs)
        kwargs = {"skip_special_tokens": True}
        if chunk_index is not None:
            kwargs["audio_chunk_index"] = chunk_index
        return processor.decode(out, **kwargs)[0].strip()

    # Warm-up so the first real file doesn't pay for MPS kernel compilation.
    t0 = time.time()
    transcribe(np.zeros(16000 * 2, dtype=np.float32))
    warmup_s = time.time() - t0

    results = []
    for path in args.audio:
        audio = load_16k_mono(path)
        dur = len(audio) / 16000
        t0 = time.time()
        text = transcribe(audio)
        if device == "mps":
            torch.mps.synchronize()
        infer_s = time.time() - t0
        log(f"[{args.model}] {path}: {infer_s:.2f}s for {dur:.1f}s audio")
        results.append({"audio": path, "text": text, "infer_s": infer_s, "audio_s": dur})

    print("RESULT " + json.dumps({
        "model": args.model, "device": device, "load_s": load_s,
        "warmup_s": warmup_s, "results": results,
        "settings": {"language": args.language, "mode": args.mode, "dtype": str(dtype)},
    }), flush=True)


if __name__ == "__main__":
    main()
