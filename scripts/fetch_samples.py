"""Fetch child-speaker test clips from speechocean762 (Apache-2.0) into ./samples/.

Uses the Hugging Face datasets-server rows API — no account or token needed.
Stdlib only:  python3 scripts/fetch_samples.py
"""
import json
import urllib.request
from pathlib import Path

# (row offset in the test split, output name) — distinct child speakers, ages 6-11
PICKS = [
    (0,    "age6m_mark_elephant"),
    (100,  "age6f_billy_blue"),
    (300,  "age7f_pity_balloon"),
    (600,  "age8m_jayme_pig"),
    (1000, "age7m_lilly_monkey"),
    (1600, "age9m_beginning"),
    (1800, "age11m_carry_far"),
]
BASE = ("https://datasets-server.huggingface.co/rows"
        "?dataset=mispeech%2Fspeechocean762&config=default&split=test")

out = Path(__file__).resolve().parents[1] / "samples"
out.mkdir(exist_ok=True)

refs = []
for offset, name in PICKS:
    with urllib.request.urlopen(f"{BASE}&offset={offset}&length=1") as r:
        row = json.load(r)["rows"][0]["row"]
    dest = out / f"{name}.wav"
    urllib.request.urlretrieve(row["audio"][0]["src"], dest)
    refs.append(f"{dest.name}  age={row['age']} {row['gender']} spk={row['speaker']}  REF: {row['text']}")
    print(f"{dest.name}  {dest.stat().st_size / 1024:.0f} KB  REF: {row['text']}")

(out / "references.txt").write_text(
    "speechocean762 (HF: mispeech/speechocean762, Apache-2.0) — reference texts\n"
    + "\n".join(refs) + "\n"
)
print(f"\n{len(PICKS)} clips in {out}/ — now run:  uv run python demo.py samples/")
