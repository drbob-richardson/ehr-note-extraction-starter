#!/usr/bin/env python3
"""Step 1: ask a model about each note. No training required.

Takes a CSV of notes, asks one question per note per variable, writes a CSV of
answers.

    python 01_extract_prompted.py --notes data/example_notes.csv \
                                  --out predictions.csv

You need a model running locally first; serve.sh starts one.

A warning about --base-url. Clinical notes are PHI. Don't point this at a
commercial API unless your vendor agreement and your privacy office have both
signed off in writing. It defaults to localhost for a reason.
"""
from __future__ import annotations
import argparse, csv, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

from variables import VARIABLES, COLUMNS, POSITIVE, NEGATIVE, NOT_PRESENT

PROMPT = """Read this hospital discharge summary and answer one question.

{text}

QUESTION: Does this note document {desc} for this patient?
Answer with exactly one of:
  positive     - the note documents it as present
  negative     - the note explicitly states it is absent, or attributes it to a relative rather than the patient
  not_present  - the note does not address it at all
Do not infer from related findings. Reply with the single label and nothing else."""


def parse_label(text: str) -> str:
    """Take the last label mentioned. Models often reason before answering."""
    t = (text or "").strip().lower()
    hits = [(t.rfind(lab), lab) for lab in (NOT_PRESENT, POSITIVE, NEGATIVE) if lab in t]
    return max(hits)[1] if hits else NOT_PRESENT


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--notes", required=True, help="CSV with note_id and text columns")
    p.add_argument("--out", default="predictions.csv")
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--max-chars", type=int, default=30000,
                   help="notes longer than this are cut; 30k covers 99%% of "
                        "discharge summaries we measured")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="try N notes first")
    a = p.parse_args()

    try:
        from openai import OpenAI
    except ImportError:
        sys.exit("pip install openai")

    with open(a.notes, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"{a.notes} is empty")
    for col in ("note_id", "text"):
        if col not in rows[0]:
            sys.exit(f"{a.notes} needs a {col!r} column; found {list(rows[0])}")
    if a.limit:
        rows = rows[: a.limit]

    client = OpenAI(base_url=a.base_url, api_key="EMPTY")
    try:
        client.models.list()
    except Exception as e:
        sys.exit(f"cannot reach {a.base_url}: {type(e).__name__}: {e}\n"
                 f"Start a model first. See serve.sh.")

    def ask(job):
        i, col, desc = job
        prompt = PROMPT.format(text=rows[i]["text"][: a.max_chars], desc=desc)
        for attempt in range(3):
            try:
                r = client.chat.completions.create(
                    model=a.model, temperature=0, max_tokens=16,
                    messages=[{"role": "user", "content": prompt}])
                return i, col, parse_label(r.choices[0].message.content), False
            except Exception:
                if attempt == 2:
                    return i, col, NOT_PRESENT, True
                time.sleep(2)

    jobs = [(i, col, desc) for col, _, desc in VARIABLES for i in range(len(rows))]
    print(f"{len(jobs):,} calls ({len(rows):,} notes x {len(COLUMNS)} variables), "
          f"concurrency {a.concurrency}", flush=True)

    preds = {col: [None] * len(rows) for col in COLUMNS}
    failed = done = 0
    t0 = time.time()
    with ThreadPoolExecutor(a.concurrency) as ex:
        for fut in as_completed([ex.submit(ask, j) for j in jobs]):
            i, col, label, bad = fut.result()
            preds[col][i] = label
            failed += bad
            done += 1
            if done % 500 == 0 or done == len(jobs):
                el = (time.time() - t0) / 60
                print(f"  {done:,}/{len(jobs):,}  {el:.1f} min  "
                      f"eta {el / done * (len(jobs) - done):.0f} min  "
                      f"failed {failed}", flush=True)

    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["note_id"] + COLUMNS)
        for i, row in enumerate(rows):
            w.writerow([row["note_id"]] + [preds[c][i] for c in COLUMNS])

    mins = (time.time() - t0) / 60
    print(f"\nwrote {a.out}  ({len(rows):,} notes, {mins:.1f} min)")
    if failed:
        print(f"WARNING: {failed:,} calls failed after 3 attempts and were "
              f"recorded as {NOT_PRESENT}")
    for col in COLUMNS:
        n = len(rows)
        pos = sum(x == POSITIVE for x in preds[col])
        neg = sum(x == NEGATIVE for x in preds[col])
        print(f"  {col:26s} positive {pos / n:6.1%}  negative {neg / n:6.1%}  "
              f"not_present {1 - (pos + neg) / n:6.1%}")


if __name__ == "__main__":
    main()
