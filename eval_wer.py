#!/usr/bin/env python3
"""Word error rate of the base model on the child speakers of speechocean762.

Usage: uv run --with jiwer --with whisper-normalizer --with pandas --with pyarrow \
           python eval_wer.py [--max-age 11] [--per-speaker 4]

Reads the test split (downloaded once to data/, about 310 MB), transcribes the first
--per-speaker utterances of every speaker up to --max-age, and writes results/wer.json and results/wer_utterances.tsv.
No audio is written to the repository.
"""
import argparse
import io
import json
import tempfile
import time
import urllib.request
from pathlib import Path

import jiwer
import pandas as pd
import soundfile as sf
import torch
from qwen_asr import Qwen3ASRModel
from transformers.utils import logging as hf_logging
from whisper_normalizer.english import EnglishTextNormalizer

hf_logging.set_verbosity_error()

MODEL_ID = "Qwen/Qwen3-ASR-1.7B"
URL = ("https://huggingface.co/datasets/mispeech/speechocean762/resolve/main/"
       "data/test-00000-of-00001.parquet")
DATA = Path("data/speechocean762-test.parquet")
OUT = Path("results")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-age", type=int, default=11)
    parser.add_argument("--per-speaker", type=int, default=4,
                        help="first N utterances of each speaker; 0 for all")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, DATA)
    frame = pd.read_parquet(DATA)
    frame = frame[frame.age <= args.max_age].reset_index(drop=True)
    if args.per_speaker:
        frame = frame.groupby("speaker", sort=False).head(args.per_speaker).reset_index(drop=True)
    if args.limit:
        frame = frame.head(args.limit)
    print(f"{len(frame)} utterances, {frame.speaker.nunique()} speakers, "
          f"ages {frame.age.min()} to {frame.age.max()}", flush=True)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = Qwen3ASRModel.from_pretrained(MODEL_ID, dtype=torch.bfloat16, max_new_tokens=300)
    model.model.to(device)
    normalize = EnglishTextNormalizer()

    rows = []
    started = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        for i, row in enumerate(frame.itertuples()):
            audio, rate = sf.read(io.BytesIO(row.audio["bytes"]))
            clip = Path(tmp) / "clip.wav"
            sf.write(clip, audio, rate)
            hypothesis = model.transcribe(str(clip), language="English")[0].text
            rows.append({
                "speaker": row.speaker, "age": row.age, "gender": row.gender,
                "seconds": round(len(audio) / rate, 2),
                "reference": normalize(row.text), "hypothesis": normalize(hypothesis),
            })
            if (i + 1) % 10 == 0:
                print(f"{i + 1}/{len(frame)}  {time.perf_counter() - started:.0f}s", flush=True)
    elapsed = time.perf_counter() - started

    table = pd.DataFrame(rows)
    table = table[table.reference.str.len() > 0]

    def wer(part: pd.DataFrame) -> float:
        return round(jiwer.wer(list(part.reference), list(part.hypothesis)), 4)

    summary = {
        "model": MODEL_ID,
        "dataset": "mispeech/speechocean762, test split",
        "max_age": args.max_age,
        "utterances_per_speaker": args.per_speaker or "all",
        "utterances": len(table),
        "speakers": int(table.speaker.nunique()),
        "reference_words": int(table.reference.str.split().str.len().sum()),
        "wer": wer(table),
        "exact_match": round(float((table.reference == table.hypothesis).mean()), 4),
        "wer_by_age": {int(age): wer(part) for age, part in table.groupby("age")},
        "audio_seconds": round(float(table.seconds.sum()), 1),
        "transcribe_seconds": round(elapsed, 1),
        "device": device,
        "normalizer": "whisper-normalizer EnglishTextNormalizer",
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "wer.json").write_text(json.dumps(summary, indent=2) + "\n")
    table.to_csv(OUT / "wer_utterances.tsv", sep="\t", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
