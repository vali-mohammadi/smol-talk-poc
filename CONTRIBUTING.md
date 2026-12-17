# Contributing

Issues and pull requests are welcome.

## Before you start

- For anything larger than a small fix, open an issue first so we can agree on the change.
- This is inference only. There is no training or fine-tuning code, and that is on purpose.
- Never commit audio. `samples/` and `data/` are git-ignored because they hold children's speech.

## Run the checks

CI cannot run the demo or the word error rate, because they download a 4.7 GB model and audio. It runs these three checks, and you can run them yourself:

```bash
uv lock --check
python -m py_compile demo.py eval_wer.py scripts/fetch_samples.py
uvx ruff check --select E4,E7,E9,F .
```

To check a change to the pipeline, run the demo on the samples and read the transcripts:

```bash
uv sync
uv run hf download Qwen/Qwen3-ASR-1.7B
python3 scripts/fetch_samples.py
uv run python demo.py samples/
```

## Changing a result

The numbers in the README come from `results/wer.json` and `results/wer_utterances.tsv`. If a change affects them, run `eval_wer.py` (about 20 minutes on an Apple M3), commit the new files, and update the README from them. Say which device you ran it on.
