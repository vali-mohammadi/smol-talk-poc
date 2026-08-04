# smol-talk-poc

POC demo of children's speech recognition based on the winning solutions from
https://github.com/drivendataorg/on-top-of-pasketti (inference only, no training).

## Key constraints
- Winners' trained weights are NOT released (official models ship Fall 2026);
  use public base model `Qwen/Qwen3-ASR-1.7B` from Hugging Face.
- Inference only — no training/fine-tuning code.
- Simplest thing that runs: one `demo.py`, no configs, no abstractions.
- Input: folder of .wav/.mp3 (default `./samples/`); if empty, stop and ask —
  never fabricate test data.
- Ask before any model/dependency download over ~5 GB.

## Wayfinder map
Work is charted as a wayfinder map on GitHub Issues:
https://github.com/vali-mohammadi/smol-talk-poc/issues/1
Tickets are sub-issues of the map with native blocked-by edges. Claim a ticket
by assigning yourself before working it; resolve with a comment + close +
one-line entry in the map's "Decisions so far".

## Hardware
Apple M3, 16 GB RAM, macOS — no CUDA. Use PyTorch MPS if it works, else CPU.

## Upstream references
Read-only clones in `upstream/` (gitignored). Re-clone if missing:
- https://github.com/drivendataorg/on-top-of-pasketti
- https://github.com/drivendataorg/childrens-speech-recognition-runtime
Winners' code: `upstream/on-top-of-pasketti/word-track/{1st,2nd} Place/`.

## Setup
```bash
uv sync                              # creates .venv from pinned pyproject/uv.lock (py3.12)
uv run hf download Qwen/Qwen3-ASR-1.7B   # one-time ~4.7 GB weight pull
uv run python demo.py samples/
```
- Inference engine: PyPI `qwen-asr==0.0.6` — the identical package both winners
  vendor and the official runtime pins. API: `Qwen3ASRModel.from_pretrained(id)`
  → `.transcribe(path, language="English")` → `[ASRTranscription(.text, .language)]`.
- Pins from 1st Place's uv.lock: torch 2.9.1, transformers 4.57.6, librosa 0.11.0,
  soundfile 0.13.1. vllm/flash-attn extras deliberately NOT installed (no macOS
  wheels; the package guards them with try/except and uses the transformers backend).
- MPS verified available on this M3; model is moved with `model.model.to("mps")`
  after load (`transcribe` reads `self.model.device` dynamically, so post-load
  moves work).

## Gotchas
- First transcribed clip includes MPS warmup (2–20 s); steady state is
  ~0.3–3 s per short clip. Model load ~10–15 s.
- transformers emits pad_token_id/temperature notices on every generate;
  demo.py silences them with `hf_logging.set_verbosity_error()`.
- Cold runs are much slower (observed 52 s load + 89 s first clip right after
  the weight download — OS cache/paging); warm runs load in ~8–15 s and settle
  to ~4–6 s per ~3 s clip.
- `samples/` holds 7 child clips (ages 6–11, distinct speakers) pulled from
  speechocean762 (HF `mispeech/speechocean762`, Apache-2.0) via the HF
  datasets-server rows API; `samples/references.txt` has the ground-truth
  texts. TalkBank/CHILDES media is behind an auth wall now — not usable
  for automated fetching.
- `gh auth status` shows a stale account label (`kave-me`); the token actually
  resolves to `vali-mohammadi`, which owns this repo.
- `samples/` is gitignored on purpose — children's speech audio must never be
  committed or pushed.
