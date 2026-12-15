# Extracting actuarial variables from clinical notes: a starter kit

Companion code for Society of Actuaries Project AIT183, *Large Language Models
for Electronic Health Records*. It is deliberately small. Four scripts, plain
CSV in and plain CSV out, no framework to learn. The point is to get a first
honest number on your own notes in an afternoon, not to reproduce the study.

If you want the full research pipeline, the tables, or the fine-tuned
checkpoints, those live with the report. This repository is the on-ramp.

## Which path to take

There are two, and the choice is mostly about whether you have labels.

**Path A, prompted model.** An open-weight general model answers a question
about each note. No training, no labelled data, running in about an hour. In
our study this reached a mean kappa of 0.73 against the coded record across 13
variables. Start here, always: it tells you whether the information you want is
even in your notes before you invest in anything else.

**Path B, fine-tuned encoder.** You train a small model per variable on your
own labelled notes. Best accuracy in our study, a mean kappa of 0.76, and once
trained it is roughly a hundred times cheaper to run than Path A. It needs
labelled data and about two GPU-hours per variable to train.

A finding worth knowing before you spend money: **a bigger model did not help.**
A 27-billion-parameter medical model scored 0.72, below an 8-billion-parameter
general model at 0.73. Across 4B, 8B and 27B the ranking never moved. Buy
labels, not parameters.

## What you need

### Data

| | Path A, prompted | Path B, fine-tuned |
|---|---|---|
| Notes to process | any number | any number |
| Labelled notes for training | none | 2,000 or more per variable helps; we used 20,000 |
| Labelled notes for evaluation | 500 to 1,000 | 500 to 1,000 |

Two CSV files, and that is the whole interface.

`notes.csv` needs `note_id` and `text`. Add `subject_id` if one patient can
appear more than once, which in claims-linked data they almost always can.

```
note_id,subject_id,text
SYN001,P001,"Discharge Summary. 64 year old admitted with cellulitis..."
```

`labels.csv` needs `note_id` and one 0/1 column per variable, named to match
`variables.py`.

```
note_id,subject_id,dx_diabetes,rx_statin,dx_copd
SYN001,P001,1,1,0
```

Three things about labels decide whether your evaluation means anything.

**Where they came from.** Labels pulled from claims or a problem list are a
*comparator*, not a reference standard. When the model and the code disagree,
either one can be right, and in our data a substantial share of code-positive
admissions had notes that did not support the code at all. Labels read off the notes themselves by a
clinical reviewer are a reference standard, and only then can you say
"accuracy". `02_score.py` reports agreement statistics for this reason.

**Three values, not two.** A reviewer should be able to say *documented
positive*, *explicitly negative*, and *not documented*. Collapsing the third
into the second is the single most common way these evaluations mislead, and
it is why `02_score.py` reports a not-present rate.

**Split by patient, not by note.** If a patient has three admissions and two
land in training while one lands in test, your test score is fiction. Pass
`--patient-col subject_id`.

### Hardware

Measured on NVIDIA L40S cards with 48 GB. Figures are per GPU.

| Task | Needs | Throughput |
|---|---|---|
| Serve an 8B model (Path A) | 1 GPU, 24 GB or more | about 1,000 notes an hour at 13 questions each |
| Serve a 27B model | 2 GPUs | about 370 notes an hour |
| Fine-tune one variable (Path B) | 1 GPU, 40 GB or more | about 2 hours for 20,000 notes at a 4,096-token window |
| Run a fine-tuned encoder | 1 GPU, 3 GB, or a laptop CPU for small batches | about 100,000 notes an hour per variable |

So a pilot on 1,000 notes needs one rentable GPU for an afternoon. A full
fine-tune of 13 variables is about 28 GPU-hours, which is a long weekend on one
card or an overnight run on four. Scoring and inference are nearly free; the
training is the only real expense.

Cloud GPU rental is the normal way in. You do not need to buy hardware to find
out whether this works for you.

### The constraint that drives all of this

**Clinical notes are protected health information, so they cannot be sent to a
commercial model API** unless your agreement with that vendor and your privacy
office both explicitly allow it. Our own data use agreement prohibits it
outright. That single fact is why every script here points at `localhost` by
default and why the models are open-weight: the notes never leave your network.

Two consequences people miss. A fine-tuned checkpoint has learned from your
notes and inherits their restrictions, so do not publish it or upload it to a
model hub. And de-identification removes information you may be counting on:
in our data, social history was redacted to the point that smoking and alcohol
variables could not be extracted at all, no matter which model we used.

## Quickstart

```bash
git clone https://github.com/drbob-richardson/ehr-note-extraction-starter
cd ehr-note-extraction-starter
pip install -r requirements.txt

# 1. serve an open-weight model locally (needs a GPU and vLLM)
./serve.sh

# 2. extract, starting with the 12 synthetic example notes
python 01_extract_prompted.py --notes data/example_notes.csv --out predictions.csv

# 3. score against the example labels
python 02_score.py --preds predictions.csv --labels data/example_labels.csv --random
```

Then swap in your own two CSVs and edit `variables.py`. That file holds the
variable list and the one-line description of each that the model actually
sees, which is the highest-leverage thing in the repository. Keep descriptions
concrete and name what a clinician would write. "diabetes mellitus" works;
"poor metabolic health" does not.

Optionally, with labelled data and a GPU:

```bash
python 03_finetune.py --notes notes.csv --labels labels.csv \
                      --variable dx_diabetes --patient-col subject_id
python 04_predict_finetuned.py --notes notes.csv --out predictions_ft.csv
python 02_score.py --preds predictions_ft.csv --labels labels.csv --random
```

## What to expect

From the study, mean over 13 variables against the coded record:

| Approach | Kappa |
|---|---|
| BioClinical ModernBERT, fine-tuned | 0.76 |
| Qwen3-8B, prompted | 0.73 |
| MedGemma 27B, prompted | 0.72 |
| Keyword baseline | 0.58 |

Per variable the spread is much wider than the averages suggest, from 0.90 for
therapeutic anticoagulants down to 0.53 for medication nonadherence. Current
conditions and active therapies extract well. Prior conditions and adherence do
not. Expect to run your own evaluation rather than inherit ours, and expect at
least one variable you care about to land in the bottom group.

Also worth calibrating against: the keyword baseline at 0.58 is not nothing. If
a model only beats regular expressions by a little on your variable, say so out
loud before building a pipeline around it.

## Files

| File | What it does |
|---|---|
| `variables.py` | the variable list and prompt descriptions; edit this first |
| `01_extract_prompted.py` | Path A. Notes in, predictions out, no training |
| `02_score.py` | agreement statistics for either path |
| `03_finetune.py` | Path B. Trains one encoder per variable |
| `04_predict_finetuned.py` | runs those checkpoints over new notes |
| `serve.sh` | starts a local vLLM endpoint |
| `data/` | 12 synthetic example notes and labels, written by hand for this repo |

The example notes are invented for illustration. They contain no real patient
data and no text from MIMIC-IV or any other corpus.

## Citing

Richardson, R., et al. *Large Language Models for Electronic Health Records.*
Society of Actuaries Research Institute, Project AIT183, 2026.
