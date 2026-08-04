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

## Setup
(to be filled in as the environment is built)

## Gotchas
(to be filled in as discovered)
