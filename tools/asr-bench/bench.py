"""
AiTranscribe ASR bench
======================

Record your voice once, run it through every local model, score each one
against what you actually said.

Models
  cohere-2b      CohereLabs/cohere-transcribe-2.0       (cohere-venv, transformers, MPS)
  cohere-nano    CohereLabs/cohere-transcribe-2.0-nano  (cohere-venv, transformers, MPS)
  parakeet-v2    nvidia/parakeet-tdt-0.6b-v2            (app backend, nemo-venv, CPU)
  parakeet-v3    nvidia/parakeet-tdt-0.6b-v3            (app backend, nemo-venv, CPU)
  whisper-large-v3  ggml-large-v3.bin                   (app backend, whisper-cli, Metal)

Cloud models (opt in with --models, or add them to old runs with --extend)
  gpt-4o-transcribe, gpt-4o-mini-transcribe, gpt-4o-mini-transcribe-2025-12-15
  Sent exactly like the app sends them (wav upload, no language hint). The API key
  comes from $OPENAI_API_KEY, else from the app's Keychain entry. Time includes upload.

Modes
  default   shows a passage, you read it aloud, WER is scored against the passage
  --free    talk about anything; afterwards the best transcript opens in your
            editor, you fix it into what you really said, then everything is scored
  --audio   skip recording and use an existing file (with --ref-file, or --free)
  --rescore re-score an old run after editing its reference.txt
  --extend  run --models on the audio of old runs and add them to those runs
            (default: the two GPT-4o models), e.g. ./run.sh --extend runs/2026*

Run it through ./run.sh, which uses the cohere-venv interpreter.
"""

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
APP_SUPPORT = Path.home() / "Library" / "Application Support" / "AiTranscribe"
COHERE_PY = APP_SUPPORT / "cohere-venv" / "bin" / "python"
NEMO_PY = APP_SUPPORT / "nemo-venv" / "bin" / "python3"

ALL_MODELS = ["cohere-2b", "cohere-nano", "parakeet-v2", "parakeet-v3", "whisper-large-v3"]
COHERE_MODELS = {"cohere-2b", "cohere-nano"}
CLOUD_MODELS = ["gpt-4o-transcribe", "gpt-4o-mini-transcribe", "gpt-4o-mini-transcribe-2025-12-15"]
DEFAULT_CLOUD = ["gpt-4o-transcribe", "gpt-4o-mini-transcribe"]

PASSAGES = [
    # 1: everyday dictation with product and tech names
    "I just pushed the fix to the staging branch, so can you pull it and check whether "
    "the onboarding flow still crashes on the microphone screen? If it does, send me the "
    "logs from the debug console and I will look at it tonight. Also, the Hugging Face "
    "download is really slow on the office network, so maybe we should mirror the "
    "Parakeet weights on our own server instead of pulling them every single time.",
    # 2: technical vocabulary
    "The backend is a FastAPI server written in Python, and the macOS client talks to it "
    "over localhost. Parakeet runs on the CPU through NVIDIA NeMo, while Whisper runs "
    "through whisper.cpp with Metal acceleration. For summaries we use a small Gemma "
    "model through MLX. The next step is to compare latency and word error rate across "
    "every model, then decide which one becomes the default for dictation.",
    # 3: conversational, fast, with names and hesitations removed
    "Honestly, I think the meeting went pretty well. Marko liked the new dashboard, but "
    "he wants the streak counter to be a bit more forgiving, like allowing one missed day "
    "per week. Ana asked whether the transcripts ever leave the laptop, and I told her "
    "that everything runs locally unless you explicitly pick a cloud provider. We should "
    "write that down somewhere visible, maybe on the privacy page of the website.",
]

FILLERS = {"uh", "um", "uhm", "umm", "er", "erm", "ah", "eh", "hmm", "mm", "mhm"}
SPELLING = {"okay": "ok", "alright": "all right", "kinda": "kind of",
            "gonna": "going to", "wanna": "want to", "gotta": "got to",
            # spelling variants of the same name are not recognition errors
            "marco": "marko", "anna": "ana", "grey": "gray"}


# ---------------------------------------------------------------------------
# text normalisation + scoring
# ---------------------------------------------------------------------------

def normalize(text: str) -> str:
    t = text.lower()
    t = t.replace("’", "'").replace("‘", "'").replace("`", "'")
    t = re.sub(r"[-–—/]", " ", t)
    t = re.sub(r"[^\w\s']", " ", t)
    t = re.sub(r"(?<!\w)'|'(?!\w)", " ", t)
    words = [SPELLING.get(w, w) for w in t.split() if w not in FILLERS]
    return " ".join(" ".join(words).split())


def merge_compounds(words: list, vocab: set) -> list:
    """Join neighbours whose concatenation is a word on the other side
    ("fast api" -> "fastapi" when the other side says "fastapi")."""
    out, i = [], 0
    while i < len(words):
        if i + 2 < len(words) and words[i] + words[i + 1] + words[i + 2] in vocab:
            out.append(words[i] + words[i + 1] + words[i + 2]); i += 3
        elif i + 1 < len(words) and words[i] + words[i + 1] in vocab:
            out.append(words[i] + words[i + 1]); i += 2
        else:
            out.append(words[i]); i += 1
    return out


def score(reference: str, hypothesis: str) -> dict:
    import jiwer
    ref_w, hyp_w = normalize(reference).split(), normalize(hypothesis).split()
    hyp_w = merge_compounds(hyp_w, set(ref_w))
    ref_w = merge_compounds(ref_w, set(hyp_w))
    ref, hyp = " ".join(ref_w), " ".join(hyp_w)
    if not ref:
        return {}
    if not hyp:
        hyp = "<empty>"
    w = jiwer.process_words(ref, hyp)
    c = jiwer.process_characters(ref, hyp)
    return {
        "wer": w.wer, "cer": c.cer,
        "sub": w.substitutions, "del": w.deletions, "ins": w.insertions,
        "ref_words": len(ref.split()),
        "diff": inline_diff(w),
    }


def inline_diff(w) -> list:
    """Error spans only: [{'op','ref','hyp'}]."""
    ref, hyp = w.references[0], w.hypotheses[0]
    out = []
    for chunk in w.alignments[0]:
        if chunk.type == "equal":
            continue
        out.append({
            "op": chunk.type,
            "ref": " ".join(ref[chunk.ref_start_idx:chunk.ref_end_idx]),
            "hyp": " ".join(hyp[chunk.hyp_start_idx:chunk.hyp_end_idx]),
        })
    return out


# ---------------------------------------------------------------------------
# recording
# ---------------------------------------------------------------------------

def pick_input_device(name_part):
    import sounddevice as sd
    if not name_part:
        return None, sd.query_devices(kind="input")["name"]
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0 and name_part.lower() in d["name"].lower():
            return i, d["name"]
    sys.exit(f"No input device matching '{name_part}'. Try --list-mics.")


def record(path: Path, mic: str | None):
    import numpy as np
    import sounddevice as sd
    import soundfile as sf

    device, device_name = pick_input_device(mic)
    frames, peak = [], [0.0]

    def cb(indata, n, t, status):
        frames.append(indata.copy())
        peak[0] = max(peak[0] * 0.9, float(np.abs(indata).max()))

    stop = threading.Event()

    def meter():
        start = time.time()
        while not stop.is_set():
            bar = "#" * int(min(peak[0] * 3, 1.0) * 30)
            print(f"\r  rec {time.time() - start:5.1f}s  [{bar:<30}]  press Enter to stop ",
                  end="", flush=True)
            time.sleep(0.1)

    print(f"\nMicrophone: {device_name}")
    input("Press Enter to START recording...")
    with sd.InputStream(samplerate=16000, channels=1, dtype="float32",
                        device=device, callback=cb):
        th = threading.Thread(target=meter, daemon=True)
        th.start()
        input()
        stop.set()
        th.join()
    print()
    audio = np.concatenate(frames)[:, 0] if frames else np.zeros(0, dtype="float32")
    sf.write(path, audio, 16000, subtype="PCM_16")
    rms = float(np.sqrt(np.mean(audio ** 2))) if len(audio) else 0.0
    print(f"Saved {len(audio) / 16000:.1f}s of audio to {path}")
    if rms < 0.002:
        print("WARNING: the recording is almost silent. Check that your terminal app has "
              "microphone access (System Settings > Privacy & Security > Microphone) "
              "or pick another mic with --mic.")


def to_16k_wav(src: Path, dst: Path):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst)], check=True)


# ---------------------------------------------------------------------------
# running models
# ---------------------------------------------------------------------------

_OPENAI_KEY = None


def openai_key() -> str:
    global _OPENAI_KEY
    if _OPENAI_KEY:
        return _OPENAI_KEY
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        print("\n(reading the OpenAI key from the app's Keychain entry; macOS may ask to allow it)")
        proc = subprocess.run(["security", "find-generic-password", "-s", "com.aitranscribe.api-keys",
                               "-a", "openai", "-w"], capture_output=True, text=True)
        key = proc.stdout.strip()
    if not key:
        sys.exit("No OpenAI key: set OPENAI_API_KEY or save a key in the app (Settings > Models > API).")
    _OPENAI_KEY = key
    return key


def run_cloud(model: str, wav: Path) -> dict:
    import requests
    import soundfile as sf
    audio_s = sf.info(str(wav)).duration
    t0 = time.time()
    try:
        with open(wav, "rb") as f:
            resp = requests.post("https://api.openai.com/v1/audio/transcriptions",
                                 headers={"Authorization": f"Bearer {openai_key()}"},
                                 data={"model": model, "response_format": "json"},
                                 files={"file": ("recording.wav", f, "audio/wav")}, timeout=180)
    except Exception as e:  # network errors
        return {"model": model, "error": str(e), "wall_s": time.time() - t0}
    wall = time.time() - t0
    if resp.status_code != 200:
        return {"model": model, "error": f"HTTP {resp.status_code}: {resp.text[:400]}", "wall_s": wall}
    return {"model": model, "text": resp.json().get("text", "").strip(), "infer_s": wall,
            "audio_s": audio_s, "load_s": 0.0, "warmup_s": 0.0, "device": "cloud (OpenAI)",
            "settings": {"provider": "openai"}, "wall_s": wall}


def run_model(model: str, wav: Path, args) -> dict:
    if model in CLOUD_MODELS:
        return run_cloud(model, wav)
    if model in COHERE_MODELS:
        cmd = [str(COHERE_PY), str(HERE / "worker_cohere.py"), "--model", model,
               "--audio", str(wav), "--language", args.language, "--mode", args.cohere_mode]
    else:
        cmd = [str(NEMO_PY), str(HERE / "worker_app.py"), "--model", model, "--audio", str(wav)]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          env={**os.environ, "TOKENIZERS_PARALLELISM": "false",
                               "PYTORCH_ENABLE_MPS_FALLBACK": "1"})
    wall = time.time() - t0
    line = next((l for l in proc.stdout.splitlines() if l.startswith("RESULT ")), None)
    if proc.returncode != 0 or line is None:
        tail = "\n".join(proc.stderr.strip().splitlines()[-15:])
        return {"model": model, "error": f"exit {proc.returncode}\n{tail}", "wall_s": wall}
    data = json.loads(line[len("RESULT "):])
    r = data["results"][0]
    return {"model": model, "text": r["text"], "infer_s": r["infer_s"],
            "audio_s": r["audio_s"], "load_s": data["load_s"], "warmup_s": data["warmup_s"],
            "device": data["device"], "settings": data["settings"], "wall_s": wall}


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

USE_COLOR = sys.stdout.isatty()


def c(code, s):
    return f"\033[{code}m{s}\033[0m" if USE_COLOR else s


def fmt_diff(diff):
    parts = []
    for d in diff:
        if d["op"] == "substitute":
            parts.append(f"{c('31', d['ref'])} -> {c('32', d['hyp'])}")
        elif d["op"] == "delete":
            parts.append(c("31", f"missed: {d['ref']}"))
        else:
            parts.append(c("33", f"extra: {d['hyp']}"))
    return parts


def report(run_dir: Path, results: list, reference: str | None):
    for r in results:
        if "error" not in r and reference:
            r["score"] = score(reference, r["text"])

    ok = [r for r in results if "error" not in r]
    if reference:
        ok.sort(key=lambda r: r["score"]["wer"])

    width = shutil.get_terminal_size((110, 20)).columns
    print("\n" + "=" * min(width, 110))
    if reference:
        print(c("1", "REFERENCE"))
        print(textwrap.fill(reference, min(width, 110)))
        print("-" * min(width, 110))

    for r in ok:
        head = f"{r['model']}"
        if reference:
            s = r["score"]
            head += f"   WER {s['wer'] * 100:5.1f}%   CER {s['cer'] * 100:5.1f}%"
        head += f"   {r['infer_s']:.2f}s for {r['audio_s']:.1f}s audio"
        print("\n" + c("1", head))
        print(textwrap.indent(textwrap.fill(r["text"] or "(empty)", min(width, 110) - 2), "  "))
        if reference and r["score"]["diff"]:
            print(c("2", "  errors:"))
            for line in fmt_diff(r["score"]["diff"]):
                print("    " + line)
    for r in results:
        if "error" in r:
            print("\n" + c("31", f"{r['model']} FAILED"))
            print(textwrap.indent(r["error"], "  "))

    # summary table
    print("\n" + c("1", "SUMMARY"))
    hdr = f"{'model':<18}{'WER':>8}{'CER':>8}{'sub/del/ins':>14}{'infer':>9}{'RTFx':>8}{'load':>8}  device"
    print(hdr)
    print("-" * len(hdr))
    rows_md = []
    for r in ok:
        rtfx = r["audio_s"] / r["infer_s"] if r["infer_s"] else 0
        if reference:
            s = r["score"]
            wer, cer = f"{s['wer'] * 100:.1f}%", f"{s['cer'] * 100:.1f}%"
            sdi = f"{s['sub']}/{s['del']}/{s['ins']}"
        else:
            wer = cer = sdi = "-"
        print(f"{r['model']:<18}{wer:>8}{cer:>8}{sdi:>14}{r['infer_s']:>8.2f}s{rtfx:>7.1f}x"
              f"{r['load_s']:>7.1f}s  {r['device']}")
        rows_md.append(f"| {r['model']} | {wer} | {cer} | {sdi} | {r['infer_s']:.2f}s | "
                       f"{rtfx:.1f}x | {r['load_s']:.1f}s | {r['device']} |")
    print("\nRTFx = seconds of audio per second of compute (higher is faster). "
          "Whisper's time includes loading the model, because whisper-cli reloads it on every "
          "call in the app too.")

    (run_dir / "results.json").write_text(json.dumps(
        {"reference": reference, "results": results}, indent=2, ensure_ascii=False))
    md = ["# ASR bench run " + run_dir.name, ""]
    if reference:
        md += ["## Reference", "", reference, ""]
    md += ["## Summary", "", "| model | WER | CER | sub/del/ins | infer | RTFx | load | device |",
           "|---|---|---|---|---|---|---|---|", *rows_md, "", "## Transcripts", ""]
    for r in ok:
        md += [f"### {r['model']}", "", r["text"] or "(empty)", ""]
        if reference and r["score"]["diff"]:
            md += ["Errors: " + "; ".join(
                f"{d['ref'] or '∅'} → {d['hyp'] or '∅'}" for d in r["score"]["diff"]), ""]
    (run_dir / "report.md").write_text("\n".join(md))
    print(f"\nSaved: {run_dir / 'report.md'}")


def summarize(run_dirs: list):
    """Pooled WER (total errors / total reference words) and speed across runs."""
    agg = {}
    for d in run_dirs:
        data = json.loads((d / "results.json").read_text())
        ref = (d / "reference.txt").read_text().strip()
        for r in data["results"]:
            if "error" in r:
                continue
            s = score(ref, r["text"])
            a = agg.setdefault(r["model"], {"err": 0, "words": 0, "audio": 0.0, "infer": 0.0,
                                            "load": [], "per_run": []})
            a["err"] += s["sub"] + s["del"] + s["ins"]
            a["words"] += s["ref_words"]
            a["audio"] += r["audio_s"]
            a["infer"] += r["infer_s"]
            a["load"].append(r["load_s"])
            a["per_run"].append(s["wer"] * 100)
    rows = sorted(agg.items(), key=lambda kv: kv[1]["err"] / kv[1]["words"])
    print(f"Pooled over {len(run_dirs)} runs: " + ", ".join(d.name for d in run_dirs))
    hdr = f"{'model':<18}{'WER':>8}{'errors':>10}{'RTFx':>8}{'load':>8}   per-run WER"
    print(hdr)
    print("-" * (len(hdr) + 20))
    for m, a in rows:
        per = "  ".join(f"{w:4.1f}" for w in a["per_run"])
        print(f"{m:<18}{a['err'] / a['words'] * 100:>7.1f}%{a['err']:>5}/{a['words']:<4}"
              f"{a['audio'] / a['infer']:>7.1f}x{sum(a['load']) / len(a['load']):>7.1f}s   {per}")


# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default=",".join(ALL_MODELS),
                   help=f"comma list, default: {','.join(ALL_MODELS)}")
    p.add_argument("--passage", type=int, default=1, help=f"1..{len(PASSAGES)}")
    p.add_argument("--free", action="store_true", help="free speech; fix the reference in your editor afterwards")
    p.add_argument("--audio", type=Path, help="use this audio file instead of recording")
    p.add_argument("--ref-file", type=Path, help="reference transcript for --audio")
    p.add_argument("--no-ref", action="store_true", help="just show transcripts, no scoring")
    p.add_argument("--mic", help="part of the input device name, e.g. AirPods")
    p.add_argument("--list-mics", action="store_true")
    p.add_argument("--language", default="en", help="Cohere language code or 'auto' (default en)")
    p.add_argument("--cohere-mode", default="verbatim", choices=["verbatim", "clean"])
    p.add_argument("--rescore", type=Path, help="re-score a previous run folder (after editing reference.txt)")
    p.add_argument("--summary", nargs="+", metavar="RUN", help="pool several run folders into one table")
    p.add_argument("--extend", nargs="+", metavar="RUN",
                   help="run --models (default: GPT-4o models) on old runs and add the results")
    args = p.parse_args()
    explicit_models = any(a == "--models" or a.startswith("--models=") for a in sys.argv[1:])

    if args.list_mics:
        import sounddevice as sd
        for d in sd.query_devices():
            if d["max_input_channels"] > 0:
                print(" -", d["name"])
        return

    if args.summary:
        summarize([Path(p).resolve() for p in args.summary])
        return

    if args.extend:
        models = [m.strip() for m in args.models.split(",") if m.strip()] if explicit_models else DEFAULT_CLOUD
        unknown = set(models) - set(ALL_MODELS) - set(CLOUD_MODELS)
        if unknown:
            sys.exit(f"Unknown models: {', '.join(sorted(unknown))}")
        dirs = [Path(d).resolve() for d in args.extend]
        dirs = [d for d in dirs if (d / "results.json").exists() and (d / "audio.wav").exists()]
        for d in dirs:
            print(c("1", f"\n### {d.name}"))
            data = json.loads((d / "results.json").read_text())
            results = [r for r in data["results"] if r.get("model") not in models]
            for m in models:
                print(f"Running {m} ...", end="", flush=True)
                r = run_model(m, d / "audio.wav", args)
                print(" failed" if "error" in r else f" done ({r['wall_s']:.1f}s)")
                results.append(r)
            ref_path = d / "reference.txt"
            report(d, results, ref_path.read_text().strip() if ref_path.exists() else None)
        if len(dirs) > 1:
            print()
            summarize([d for d in dirs if (d / "reference.txt").exists()])
        return

    if args.rescore:
        run_dir = args.rescore.resolve()
        data = json.loads((run_dir / "results.json").read_text())
        ref = (run_dir / "reference.txt").read_text().strip()
        report(run_dir, data["results"], ref)
        return

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = set(models) - set(ALL_MODELS) - set(CLOUD_MODELS)
    if unknown:
        sys.exit(f"Unknown models: {', '.join(sorted(unknown))}")

    run_dir = RUNS / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)
    wav = run_dir / "audio.wav"

    reference = None
    if args.audio:
        to_16k_wav(args.audio, wav)
        if args.ref_file:
            reference = args.ref_file.read_text().strip()
    else:
        if not args.free and not args.no_ref:
            reference = PASSAGES[args.passage - 1]
            print(c("1", f"\nRead this aloud, at your normal pace (passage {args.passage}):\n"))
            print(textwrap.indent(textwrap.fill(reference, 90), "    "))
        elif args.free:
            print(c("1", "\nFree mode: talk about anything for 30-90 seconds."))
        record(wav, args.mic)

    results = []
    for m in models:
        print(f"Running {m} ...", end="", flush=True)
        r = run_model(m, wav, args)
        print(" failed" if "error" in r else f" done ({r['wall_s']:.0f}s)")
        results.append(r)

    if args.free and not reference and not args.no_ref:
        ok = [r for r in results if "error" not in r]
        draft = next((r for r in ok if r["model"] == "cohere-2b"), ok[0] if ok else None)
        ref_path = run_dir / "reference.txt"
        ref_path.write_text((draft["text"] if draft else "") + "\n")
        editor = os.environ.get("EDITOR", "nano")
        print(f"\nOpening the {draft['model'] if draft else 'empty'} transcript in {editor}. "
              "Fix it into exactly what you said, save, and quit.")
        input("Press Enter to open the editor...")
        subprocess.call([editor, str(ref_path)])
        reference = ref_path.read_text().strip()
        if draft:
            print(f"Note: the draft came from {draft['model']}, so leftover mistakes you "
                  "didn't spot would favour it. Read the draft carefully.")
    if reference:
        (run_dir / "reference.txt").write_text(reference + "\n")

    report(run_dir, results, reference)


if __name__ == "__main__":
    main()
