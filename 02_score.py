#!/usr/bin/env python3
"""Step 2: see how the predictions did.

    python 02_score.py --preds predictions.csv --labels data/example_labels.csv

This reports agreement, not accuracy, and the difference is not pedantry. If a
clinical reviewer read your notes and labelled what they saw, you have a
reference standard and "accuracy" is the right word. If your labels came from
claims or a problem list, you have a comparator instead, and a disagreement
tells you the two sources differ without telling you which one is wrong. A code
can be perfectly correct about a condition the note never mentions.

What each column means:

  PPA    Positive percent agreement. Of the records your labels call positive,
         how many did the model also call positive? This is recall under a
         different name, and the name change is the point: it reminds you the
         thing you're comparing against isn't ground truth.
  NPA    Same idea for the negatives.
  PPA-C  The same two numbers, but only over notes where the model actually
  NPA-C  committed to an answer. Drops not_present. Tells you how it does when
         it does speak up.
  APP    Of the records the model called positive, how many do your labels
         agree on? This one only means something if your evaluation sample has
         natural prevalence. Balance or enrich the sample and it inflates, so
         you get n/a unless you pass --random to say the sample is natural.
  NPR    How often the model declined to answer.
  Kappa  Cohen's kappa, with not_present folded into negative, since that's how
         a yes/no pipeline would actually ship it. Chance-corrected, so this is
         the number to use when comparing variables with different prevalence.
"""
from __future__ import annotations
import argparse, csv, sys
from variables import COLUMNS, DISPLAY, POSITIVE, NEGATIVE, NOT_PRESENT


def read_csv(path, key="note_id"):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"{path} is empty")
    if key not in rows[0]:
        sys.exit(f"{path} needs a {key!r} column; found {list(rows[0])}")
    return {r[key]: r for r in rows}


def truthy(v):
    return str(v).strip().lower() in ("1", "true", "yes", "y", "t", "positive")


def kappa(gold, pred_pos):
    n = len(gold)
    if n == 0:
        return float("nan")
    agree = sum(g == p for g, p in zip(gold, pred_pos)) / n
    pg = sum(gold) / n
    pp = sum(pred_pos) / n
    exp = pg * pp + (1 - pg) * (1 - pp)
    return (agree - exp) / (1 - exp) if exp < 1 else float("nan")


def score(gold, pred, natural_prevalence):
    pos = [p == POSITIVE for p in pred]
    cp = sum(gold)
    cn = len(gold) - cp
    ppa_k = sum(g and p for g, p in zip(gold, pos))
    npa_k = sum((not g) and (not p) for g, p in zip(gold, pos))
    spoke = [p != NOT_PRESENT for p in pred]
    cppa_n = sum(g and s for g, s in zip(gold, spoke))
    cppa_k = sum(g and s and p for g, s, p in zip(gold, spoke, pos))
    cnpa_n = sum((not g) and s for g, s in zip(gold, spoke))
    cnpa_k = sum((not g) and p == NEGATIVE for g, p in zip(gold, pred))
    model_pos = sum(pos)
    div = lambda a, b: a / b if b else float("nan")
    return dict(
        n=len(gold), n_pos=cp, n_neg=cn,
        ppa=div(ppa_k, cp), npa=div(npa_k, cn),
        ppa_cond=div(cppa_k, cppa_n), npa_cond=div(cnpa_k, cnpa_n),
        app=div(ppa_k, model_pos) if natural_prevalence else float("nan"),
        npr=sum(p == NOT_PRESENT for p in pred) / len(gold),
        kappa=kappa(gold, pos),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preds", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--random", action="store_true",
                   help="the evaluation sample has natural prevalence, so APP "
                        "is meaningful; omit for a balanced or enriched sample")
    a = p.parse_args()

    preds = read_csv(a.preds)
    labels = read_csv(a.labels)
    shared = [k for k in preds if k in labels]
    if not shared:
        sys.exit("no note_id appears in both files")
    print(f"{len(shared):,} notes matched "
          f"({len(preds):,} predicted, {len(labels):,} labelled)\n")

    hdr = (f"{'variable':30s} {'n':>6s} {'pos':>6s} {'Kappa':>7s} {'PPA':>7s} "
           f"{'PPA-C':>7s} {'NPA':>7s} {'NPA-C':>7s} {'APP':>7s} {'NPR':>7s}")
    print(hdr)
    print("-" * len(hdr))
    kept = []
    for col in COLUMNS:
        if col not in next(iter(labels.values())):
            continue
        gold = [truthy(labels[k][col]) for k in shared]
        pred = [preds[k].get(col, NOT_PRESENT) for k in shared]
        r = score(gold, pred, a.random)
        kept.append(r)
        f = lambda x: "    n/a" if x != x else f"{x:7.3f}"
        print(f"{DISPLAY[col][:30]:30s} {r['n']:6,d} {r['n_pos']:6,d} "
              f"{f(r['kappa'])} {f(r['ppa'])} {f(r['ppa_cond'])} {f(r['npa'])} "
              f"{f(r['npa_cond'])} {f(r['app'])} {f(r['npr'])}")
    if kept:
        print("-" * len(hdr))
        mean = lambda key: sum(r[key] for r in kept) / len(kept)
        print(f"{'mean over ' + str(len(kept)) + ' variables':30s} "
              f"{'':>6s} {'':>6s} {mean('kappa'):7.3f} {mean('ppa'):7.3f} "
              f"{mean('ppa_cond'):7.3f} {mean('npa'):7.3f} "
              f"{mean('npa_cond'):7.3f}")
    if not a.random:
        print("\nAPP is n/a: pass --random if this sample has natural prevalence.")


if __name__ == "__main__":
    main()
