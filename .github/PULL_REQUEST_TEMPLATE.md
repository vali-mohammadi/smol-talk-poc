## What changes

<!-- One or two sentences. -->

## Why

<!-- The problem this solves. Link an issue if there is one. -->

## Checks

- [ ] `uv lock --check`, `python -m py_compile` on the scripts and `uvx ruff check --select E4,E7,E9,F .` pass
- [ ] If the pipeline changed: `demo.py` ran on the samples and the transcripts look right
- [ ] If a result changed: `results/` and the README are updated, and the device is stated
- [ ] No audio, `samples/` or `data/` files in the diff
