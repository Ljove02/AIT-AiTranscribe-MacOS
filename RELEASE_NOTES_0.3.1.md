# v0.3.1 — Cohere Transcribe 2: the most accurate local models yet

v0.3.1 adds two new local models, **Cohere Transcribe 2** and **Cohere Transcribe 2 Nano**. In our benchmark they beat every other model in the app, including the cloud ones. Cohere Transcribe 2 makes the fewest mistakes of any model we tested. Nano comes second on accuracy and is the fastest model AiTranscribe has ever shipped. Both run fully on your Mac, on the Apple Silicon GPU, with nothing sent anywhere.

---

## New: Cohere Transcribe 2 and 2 Nano

| | Cohere Transcribe 2 | Cohere Transcribe 2 Nano |
|---|---|---|
| Badge | **Most Accurate** | **Fastest** |
| Download | ~4.1 GB | ~0.9 GB |
| Memory while loaded | ~4.9 GB | ~1.8 GB |
| Load time | ~2.5 s | under 1 s |
| Speed | ~16–19× real time | ~50–58× real time |
| Languages | 14, with auto-detection | 14, with auto-detection |

- **Fast in real use.** With Cohere Transcribe 2, a 90-second dictation transcribed in 5.6 s. Nano handles 30 seconds of audio in about 0.6 s.
- **Clean transcripts by default.** Filler words like "uh" and "um" and false starts are removed, which suits dictation.
- **Language auto-detection.** Clips under 4 seconds are treated as English, because detection isn't reliable on very short clips.
- **Works everywhere models do:** dictation, Sessions, batch transcription of long recordings, and auto-processing.
- **No backend restart.** Switching to or between Cohere models takes a few seconds. Unloading a Cohere model gives all of its memory back.

**Which one should I pick?** Nano is the recommended model in onboarding. It's almost as accurate, very fast, and light on memory. Pick Cohere Transcribe 2 when accuracy matters most and you have the RAM to spare (16 GB or more recommended).

**Languages:** English, French, German, Spanish, Italian, Portuguese, Dutch, Polish, Greek, Arabic, Chinese, Japanese, Korean and Vietnamese. For any other language, Whisper large v3 (99+ languages) is still the model to use.

---

## Benchmark

We recorded four clips of real speech: three read passages full of product names and technical terms, and one stretch of free, unscripted talk. That's about 500 words of English from one speaker. Every model transcribed the same audio, and each transcript was scored against what was actually said.

**Real mistakes** count misheard, missing or added words. Some models also drop filler words and repeated words you actually said ("like", "you know", "to, to, to"); we count those separately, because for dictation that tidying can be a feature.

| Model | Real mistakes | Dropped fillers / repeats | Word error rate (strict) | Speed |
|---|---|---|---|---|
| **Cohere Transcribe 2** | **1.0%** | 3 | **1.6%** | 19× |
| **Cohere Transcribe 2 Nano** | 2.3% | 4 | 3.1% | **58×** |
| Parakeet v2 | 3.5% | 13 | 6.1% | 33× |
| GPT-4o mini Transcribe (cloud) | 3.9% | 17 | 7.2% | 29×\* |
| Whisper large v3 | 4.3% | 35 | 11.1% | 6× |
| Parakeet v3 | 4.9% | 10 | 6.8% | 32× |
| GPT-4o Transcribe (cloud) | 5.5% | 43 | 13.9% | 20×\* |

"Speed" means seconds of audio transcribed per second of processing; higher is faster. \*Cloud times include uploading the audio.

- **Strict word error rate** counts every difference, including dropped fillers. GPT-4o Transcribe looks worse there mostly because it tidies speech heavily. Even counting only real mistakes, though, it sometimes drops whole phrases of actual content.
- **Hard words for every model:** they all heard "Parakeet" as pocket, parquet or parking. Cohere models also got company and product names right where others failed, for example "Mainsail" → "main sale" (Parakeet) and "True Arrow" → "Truero" (Whisper).
- **Read passages only** (the fairest subset, since each is scored against the exact passage text): the ranking is the same. Cohere Transcribe 2 has 1.6% real mistakes; Nano, Parakeet v2 and GPT-4o mini tie at 3.9%; GPT-4o is 5.2%.

This is a small benchmark, with one speaker and English only, so treat it as a strong signal, not a lab result. The tool that produced it ships in this release (`tools/asr-bench`), so you can run it on your own voice.

---

## Updated model scale

The speed and accuracy bars in **Settings → Models** are re-ranked from these results:

- Cohere Transcribe 2 is now the most accurate model.
- Cohere Transcribe 2 Nano is the fastest, and close behind on accuracy.
- Whisper large v3 is shown honestly as the slowest local model. It's still the one for languages Cohere doesn't cover.

The Cohere section appears first in the model list, and onboarding now recommends Cohere Nano instead of Parakeet v2.

---

## Installing the Cohere runtime

Cohere models need a newer version of the transformers library than the Parakeet models allow, so they run in their own small runtime, installed in one click:

1. Open **Settings → Models** and click **Install Runtime** on a Cohere card. It works like the AI Summaries runtime.
2. Download the model and click **Load**.

**Requirements:**
- Apple Silicon.
- **Python 3.12–3.15**. 3.12 or 3.13 is recommended. Python 3.11 isn't supported, because some required packages have no Apple Silicon builds for it.
- AiTranscribe finds Python wherever you installed it: python.org, Homebrew, pyenv or uv. If none of those has a suitable version, the installer tells you exactly what to install (for example `brew install python@3.13`).

---

## Other Changes

- **One place for the version number.** The version is set once in the Xcode project and read by the app, the update checker, the backend and the build script. `./bump_version.sh` changes it everywhere at once.
- **Resetting the app** also removes downloaded Cohere models.
- **Session model hints** describe Cohere and Whisper correctly. Whisper large v3 is no longer called the "highest accuracy" model.

---

## Tested

- Clean install of the Cohere runtime from scratch, then transcription with both models
- Dictation, Sessions, batch transcription of long recordings (93 s audio in 2 chunks), model switching and unloading
- Both backend modes, including the bundled app backend
- Download progress, delete, and reset
- Full production build

---

**Full Changelog**: https://github.com/Ljove02/AIT-AiTranscribe-MacOS/compare/v0.3.0...v0.3.1
