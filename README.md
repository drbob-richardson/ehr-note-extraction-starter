# EHR note extraction starter kit

Companion code for Society of Actuaries Project AIT183, *Large Language Models
for Electronic Health Records*.

Four scripts that pull variables such as "does this note document diabetes" out
of clinical notes. CSV in, CSV out, no configuration beyond file paths.

The report has the study design and the per-variable results. This repository is
the process.

## Which approach to use

**If you have no labeled data:** run a prompted model, `01_extract_prompted.py`.
No training. Running in about an hour.

**If you have labeled notes:** fine-tune an encoder, `03_finetune.py`. More
accurate and much cheaper to run, but it needs a few thousand labeled notes per
variable and about two GPU-hours of training for each one.

Start with the prompted model either way. It shows whether the information is in
your notes before you pay to label anything.

Both write the same output format and both are scored by `02_score.py`.

## Data

Two CSV files.

**notes.csv** needs `note_id` and `text`, plus `subject_id` if a patient can
appear more than once. In claims-linked data they usually can.

```
note_id,subject_id,text
SYN001,P001,"Discharge Summary. 64 year old admitted with cellulitis..."
```

**labels.csv** needs `note_id` and a 0/1 column per variable, named to match
`variables.py`.

```
note_id,subject_id,dx_diabetes,rx_statin,dx_copd
SYN001,P001,1,1,0
```

How many labels you need:

- Prompted run: none for training, 500 to 1,000 for evaluation.
- Fine-tuning: the same evaluation set, plus a few thousand per variable for
  training.

Three rules for the labels themselves:

1. **Labels from claims or a problem list are a comparator, not a reference
   standard.** A code can be right about a condition the note never mentions, so
   a disagreement does not mean the model is wrong. Only labels read off the
   notes by a clinical reviewer support the word "accuracy". This is why
   `02_score.py` reports agreement.
2. **Give reviewers three values:** documented positive, explicitly negative,
   not documented. Collapsing the third into the second is the usual way these
   evaluations mislead.
3. **Split by patient.** Pass `--patient-col subject_id`. Split by note instead
   and a patient with three admissions lands on both sides, which makes the test
   score optimistic.

## Hardware

Measured on NVIDIA L40S cards with 48 GB, per GPU:

| Task | Needs | Speed |
|---|---|---|
| Serve an 8B model | 1 GPU, 24 GB or more | about 1,000 notes/hour at 13 questions each |
| Serve a 27B model | 2 GPUs | about 370 notes/hour |
| Fine-tune one variable | 1 GPU, 40 GB or more | about 2 hours on 20,000 notes, 4,096-token window |
| Run a fine-tuned encoder | 1 GPU and 3 GB, or a laptop CPU for small jobs | about 100,000 notes/hour per variable |

What that costs in practice:

- A 1,000-note pilot: one rented GPU for an afternoon.
- Fine-tuning thirteen variables: about 28 GPU-hours, so one card over a long
  weekend or four cards overnight.
- Running anything after training: negligible.

Cloud rental covers all of it. You do not need to buy hardware to find out
whether this works.

## Privacy

Clinical notes are protected health information. Do not send them to a
commercial model API unless your vendor agreement and your privacy office both
permit it in writing. Our own data use agreement prohibits it outright. Every
script here defaults to `localhost`.

- A fine-tuned checkpoint has learned from your notes and carries the same
  restrictions they do. Do not publish it or upload it to a model hub.
- De-identification may have stripped fields you are counting on. Check that
  they survived before planning around them.

## Running it

```bash
git clone https://github.com/drbob-richardson/ehr-note-extraction-starter
cd ehr-note-extraction-starter
pip install -r requirements.txt

# serve a model locally (needs a GPU and vLLM)
./serve.sh

# extract, using the 12 synthetic notes included here
python 01_extract_prompted.py --notes data/example_notes.csv --out predictions.csv

# score the result
python 02_score.py --preds predictions.csv --labels data/example_labels.csv --random
```

Then point it at your own two files and edit `variables.py`. Those one-line
descriptions are what the model actually sees, and they matter more than
anything else here. Use the words a clinician writes in the note: "diabetes
mellitus", not "poor metabolic health".

With labels and a GPU:

```bash
python 03_finetune.py --notes notes.csv --labels labels.csv \
                      --variable dx_diabetes --patient-col subject_id
python 04_predict_finetuned.py --notes notes.csv --out predictions_ft.csv
python 02_score.py --preds predictions_ft.csv --labels labels.csv --random
```

## Reading the output

- Score each variable separately. An average across variables hides the ones
  that are failing.
- Write a keyword baseline and score it with the same script. If the model
  barely beats a regular expression, say so before anyone builds a pipeline.
- Read the not-present rate next to the agreement figures. A model that often
  declines to answer can still look acceptable on the records where it does
  answer.

## Files

| File | |
|---|---|
| `variables.py` | the variable list and prompt descriptions; edit this first |
| `01_extract_prompted.py` | notes in, predictions out, no training |
| `02_score.py` | agreement statistics for either approach |
| `03_finetune.py` | trains one encoder per variable |
| `04_predict_finetuned.py` | runs those checkpoints over new notes |
| `serve.sh` | starts a local vLLM endpoint |
| `data/` | 12 synthetic notes and labels written for this repository |

The example notes were invented for illustration. They contain no real patient
data and no text from MIMIC-IV or any other corpus.

## Citation

Richardson, R., et al. *Large Language Models for Electronic Health Records.*
Society of Actuaries Research Institute, Project AIT183, 2026.
