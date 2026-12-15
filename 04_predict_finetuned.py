#!/usr/bin/env python3
"""Step 4 (optional): run the trained checkpoints over new notes.

    python 04_predict_finetuned.py --notes data/example_notes.csv \
                                   --checkpoints checkpoints \
                                   --out predictions_ft.csv

The output has the same shape as 01_extract_prompted.py, so 02_score.py reads
either one. A two-class encoder never returns not_present; it assigns positive
or negative to every note whether or not the note addresses the variable.

This step is inexpensive. We measured about 110,000 notes an hour on a single
GPU at a 4,096-token window, using under 3 GB. The cost is all in step 3.
"""
from __future__ import annotations
import argparse, csv, sys
from pathlib import Path

from variables import COLUMNS, POSITIVE, NEGATIVE


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--notes", required=True)
    p.add_argument("--checkpoints", default="checkpoints")
    p.add_argument("--out", default="predictions_ft.csv")
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--batch", type=int, default=8)
    a = p.parse_args()

    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    ckpt_root = Path(a.checkpoints)
    found = [c for c in COLUMNS if (ckpt_root / c / "config.json").exists()]
    if not found:
        sys.exit(f"no checkpoints under {ckpt_root}. Run 03_finetune.py first.")
    print(f"checkpoints found for {len(found)} of {len(COLUMNS)} variables: "
          f"{', '.join(found)}")

    with open(a.notes, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    texts = [r["text"] for r in rows]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        print("WARNING: no GPU, running on CPU. Fine for a few hundred notes.")

    preds = {}
    for var in found:
        d = ckpt_root / var
        tok = AutoTokenizer.from_pretrained(d)
        model = AutoModelForSequenceClassification.from_pretrained(d).to(dev).eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), a.batch):
                enc = tok(texts[i:i + a.batch], truncation=True,
                          max_length=a.max_len, padding=True,
                          return_tensors="pt").to(dev)
                out += model(**enc).logits.argmax(-1).tolist()
        preds[var] = [POSITIVE if v == 1 else NEGATIVE for v in out]
        print(f"  {var:26s} positive {sum(v == 1 for v in out) / len(out):6.1%}")
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()

    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["note_id"] + found)
        for i, r in enumerate(rows):
            w.writerow([r["note_id"]] + [preds[v][i] for v in found])
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
