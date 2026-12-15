#!/usr/bin/env python3
"""Step 3 (optional): train an encoder on your own labelled notes.

One model per variable. You'll need a GPU and labels. What you get back is the
most accurate approach we tested, and one that costs almost nothing to run once
it's trained.

    python 03_finetune.py --notes data/example_notes.csv \
                          --labels data/example_labels.csv \
                          --variable dx_diabetes \
                          --out-dir checkpoints

Split by patient, not by note. If a patient has three admissions and two end up
in training while one ends up in test, the model has effectively seen the answer
already and your test score means nothing. Pass --patient-col and this handles
it. Leave it off and the script splits by note and complains at you about it.
"""
from __future__ import annotations
import argparse, csv, json, sys, time
from pathlib import Path

from variables import COLUMNS


def truthy(v):
    return str(v).strip().lower() in ("1", "true", "yes", "y", "t", "positive")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--notes", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--variable", required=True, help=f"one of: {', '.join(COLUMNS)}")
    p.add_argument("--model", default="thomas-sounack/BioClinical-ModernBERT-base")
    p.add_argument("--out-dir", default="checkpoints")
    p.add_argument("--patient-col", default="",
                   help="column in the labels file identifying the patient")
    p.add_argument("--max-len", type=int, default=4096,
                   help="tokens; ModernBERT handles 8192, BERT only 512")
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    import numpy as np
    import torch
    from torch import nn
    from torch.utils.data import Dataset
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                             TrainingArguments, Trainer)
    from sklearn.metrics import cohen_kappa_score, confusion_matrix

    if not torch.cuda.is_available():
        sys.exit("no GPU visible. Fine-tuning on CPU is not practical; "
                 "use 01_extract_prompted.py instead, or rent a GPU.")

    with open(a.notes, newline="", encoding="utf-8") as f:
        notes = {r["note_id"]: r["text"] for r in csv.DictReader(f)}
    with open(a.labels, newline="", encoding="utf-8") as f:
        labels = list(csv.DictReader(f))
    if a.variable not in labels[0]:
        sys.exit(f"{a.labels} has no column {a.variable!r}; found {list(labels[0])}")

    rows = [r for r in labels if r["note_id"] in notes]
    if len(rows) < 50:
        sys.exit(f"only {len(rows)} notes matched; too few to train or trust")

    rng = np.random.default_rng(a.seed)
    if a.patient_col and a.patient_col in rows[0]:
        groups = sorted({r[a.patient_col] for r in rows})
        rng.shuffle(groups)
        held = set(groups[: max(1, int(len(groups) * a.test_frac))])
        is_test = [r[a.patient_col] in held for r in rows]
        print(f"split by {a.patient_col}: {len(groups):,} patients, "
              f"{len(held):,} held out")
    else:
        print("WARNING: splitting by note, not by patient. If one patient has "
              "several notes your test score will be optimistic. Pass "
              "--patient-col to fix this.")
        idx = rng.permutation(len(rows))
        held = set(idx[: max(1, int(len(rows) * a.test_frac))].tolist())
        is_test = [i in held for i in range(len(rows))]

    X = [notes[r["note_id"]] for r in rows]
    y = [int(truthy(r[a.variable])) for r in rows]
    Xtr = [x for x, t in zip(X, is_test) if not t]
    ytr = [v for v, t in zip(y, is_test) if not t]
    Xte = [x for x, t in zip(X, is_test) if t]
    yte = [v for v, t in zip(y, is_test) if t]
    print(f"train {len(ytr):,} ({sum(ytr):,} positive)   "
          f"test {len(yte):,} ({sum(yte):,} positive)")
    if len(set(ytr)) < 2:
        sys.exit("training set has only one class")

    tok = AutoTokenizer.from_pretrained(a.model)

    class DS(Dataset):
        def __init__(s, texts, ys): s.t, s.y = texts, ys
        def __len__(s): return len(s.y)
        def __getitem__(s, i):
            e = tok(s.t[i], truncation=True, max_length=a.max_len,
                    padding="max_length")
            e = {k: torch.tensor(v) for k, v in e.items()}
            e["labels"] = torch.tensor(s.y[i])
            return e

    # Inverse-frequency weights. Rare variables need this: at 3% positive an
    # unweighted loss converges to always-negative, which scores 97% "accuracy"
    # and is useless.
    cnt = np.bincount(ytr, minlength=2).astype(float)
    w = torch.tensor((cnt.sum() / np.maximum(cnt, 1)) / 2,
                     dtype=torch.float32).cuda()
    print(f"class weights: negative {w[0]:.2f}, positive {w[1]:.2f}")

    class WTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            lab = inputs.pop("labels")
            out = model(**inputs)
            loss = nn.CrossEntropyLoss(weight=w)(out.logits, lab)
            return (loss, out) if return_outputs else loss

    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2)
    out_dir = Path(a.out_dir) / a.variable
    t0 = time.time()
    trainer = WTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=f"/tmp/ft_{a.variable}", num_train_epochs=a.epochs,
            per_device_train_batch_size=a.batch,
            per_device_eval_batch_size=a.batch * 2,
            gradient_accumulation_steps=a.accum, learning_rate=2e-5,
            warmup_steps=100, weight_decay=0.01, bf16=True, logging_steps=50,
            save_strategy="no", report_to=[], disable_tqdm=True,
            gradient_checkpointing=a.max_len > 2048, seed=a.seed),
        train_dataset=DS(Xtr, ytr))
    trainer.train()
    pred = trainer.predict(DS(Xte, yte)).predictions.argmax(-1)
    minutes = (time.time() - t0) / 60

    cm = confusion_matrix(yte, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    div = lambda x, n: x / n if n else float("nan")
    res = dict(variable=a.variable, model=a.model, n_train=len(ytr),
               n_test=len(yte), minutes=round(minutes, 1),
               ppa=div(tp, tp + fn), npa=div(tn, tn + fp),
               app=div(tp, tp + fp),
               kappa=float(cohen_kappa_score(yte, pred)),
               confusion=cm.tolist())
    print(f"\nPPA {res['ppa']:.3f}  NPA {res['npa']:.3f}  APP {res['app']:.3f}  "
          f"kappa {res['kappa']:.3f}   ({minutes:.0f} min)")

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    (out_dir / "result.json").write_text(json.dumps(res, indent=2))
    print(f"saved {out_dir}")
    print("\nNOTE: this checkpoint has learned from your notes and may carry "
          "information derived from them. Treat it like the data: do not "
          "publish it or upload it to a model hub.")


if __name__ == "__main__":
    main()
