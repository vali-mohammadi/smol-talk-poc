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
(to be filled in as the environment is built)

## Gotchas
- `gh auth status` shows a stale account label (`kave-me`); the token actually
  resolves to `vali-mohammadi`, which owns this repo.
- `samples/` is gitignored on purpose — children's speech audio must never be
  committed or pushed.
