# Pulling actuarial variables out of clinical notes

Companion code for Society of Actuaries Project AIT183, *Large Language Models
for Electronic Health Records*.

Four scripts. CSV in, CSV out. Nothing to configure beyond a file path, and no
framework to learn. You should be able to get a real number on your own notes
in an afternoon.

This isn't the research pipeline. That one has thirteen variables, six models,
a synthetic corpus and a lot of bookkeeping, and it lives with the report. This
is just the on-ramp.

## Two ways in

Which one you pick comes down to whether you have labels.

**Prompted model.** An open-weight model reads each note and answers a
question about it. No training, no labelled data, up and running in an hour. In
our study this landed at a mean kappa of 0.73 against the coded record across
thirteen variables. Start here no matter what you eventually plan to do, because
it answers the question that comes before everything else: is the information
you want actually written in these notes?

**Fine-tuned encoder.** You train a small model per variable on labelled notes
of your own. This was the most accurate approach we tested, mean kappa 0.76, and
once it's trained it costs almost nothing to run. The catch is the labels, plus
roughly two GPU-hours of training per variable.

One result worth knowing before you start shopping: bigger models did not help.
MedGemma 27B, built specifically for medicine, scored 0.72. Qwen3-8B, a general
model a third the size, scored 0.73. We saw the same thing at 4B. If you have
money to spend, spend it on labels.

## What you need

### Data

Two CSV files. That's the whole interface.

`notes.csv` wants `note_id` and `text`. Include `subject_id` too if a patient
can show up more than once, which in claims-linked data they nearly always can.

```
note_id,subject_id,text
SYN001,P001,"Discharge Summary. 64 year old admitted with cellulitis..."
```

`labels.csv` wants `note_id` and a 0/1 column per variable, named to match
`variables.py`.

```
note_id,subject_id,dx_diabetes,rx_statin,dx_copd
SYN001,P001,1,1,0
```

How many you need depends on the path. For a prompted run, none for training
and 500 to 1,000 labelled notes to evaluate against. For fine-tuning, the same
evaluation set plus a few thousand labelled notes per variable for training. We
trained on 20,000 and the curve was still rising slowly, but the gains past a
few thousand were small.

Three things about those labels matter more than anything else in this repo.

**Know where they came from.** If your labels are claims codes or problem-list
entries, they are a *comparator*, not a reference standard. When the model and
the code disagree, either one can be wrong, and in our data a lot of
code-positive admissions had notes that never mentioned the condition. Calling
that a model error is a mistake. If a clinical reviewer read the notes and
labelled what they saw, then you have a reference standard and you can say
"accuracy". Otherwise you're measuring agreement, which is why `02_score.py`
reports agreement.

**Give reviewers three buttons, not two.** Documented positive, explicitly
negative, and not documented. Folding that third option into "negative" is the
most common way one of these evaluations ends up lying to you, and it's why the
scorer tracks how often the model declines to answer.

**Split by patient, not by note.** Three admissions for one patient, two in
training and one in test, and your test score is fiction. Pass
`--patient-col subject_id` and the script handles it.

### Hardware

Measured on L40S cards with 48 GB, per GPU:

| Task | Needs | Speed |
|---|---|---|
| Serve an 8B model | 1 GPU, 24 GB+ | ~1,000 notes/hour at 13 questions each |
| Serve a 27B model | 2 GPUs | ~370 notes/hour |
| Fine-tune one variable | 1 GPU, 40 GB+ | ~2 hours on 20,000 notes, 4,096-token window |
| Run a fine-tuned encoder | 1 GPU and 3 GB, or a laptop CPU for small jobs | ~100,000 notes/hour per variable |

A thousand-note pilot is one rented GPU for an afternoon. Fine-tuning all
thirteen variables came to about 28 GPU-hours, which is one card over a long
weekend or four cards overnight. Everything after training is close to free. You
do not need to buy hardware to find out whether this works.

### The thing that actually constrains you

Clinical notes are PHI, so you can't send them to a commercial model API unless
your vendor agreement and your privacy office both say you can in writing. Ours
forbids it outright. That one fact is why every script here points at
`localhost` and why the models are open-weight. The notes stay on your network.

Two things people trip over. A fine-tuned checkpoint has learned from your notes
and carries the same restrictions they do, so don't publish it or push it to a
model hub. And de-identification will have removed things you may be counting
on. In our data, social history was scrubbed hard enough that smoking and
alcohol were simply not recoverable, by any model, at any size.

## Getting started

```bash
git clone https://github.com/drbob-richardson/ehr-note-extraction-starter
cd ehr-note-extraction-starter
pip install -r requirements.txt

# serve a model locally (needs a GPU and vLLM)
./serve.sh

# extract, using the 12 synthetic notes that ship with the repo
python 01_extract_prompted.py --notes data/example_notes.csv --out predictions.csv

# see how it did
python 02_score.py --preds predictions.csv --labels data/example_labels.csv --random
```

Once that runs, point it at your own two CSVs and open `variables.py`. That file
holds your variable list and the one-line description of each that the model
actually sees, and it's the highest-leverage thing here by a wide margin. Be
concrete. Name what a clinician would write. "diabetes mellitus" works; "poor
metabolic health" gets you noise.

With labels and a GPU:

```bash
python 03_finetune.py --notes notes.csv --labels labels.csv \
                      --variable dx_diabetes --patient-col subject_id
python 04_predict_finetuned.py --notes notes.csv --out predictions_ft.csv
python 02_score.py --preds predictions_ft.csv --labels labels.csv --random
```

## What to expect

Mean kappa over thirteen variables, against the coded record:

| Approach | Kappa |
|---|---|
| BioClinical ModernBERT, fine-tuned | 0.76 |
| Qwen3-8B, prompted | 0.73 |
| MedGemma 27B, prompted | 0.72 |
| Keyword baseline | 0.58 |

Those averages hide more than they show. Per variable we ranged from 0.90 on
therapeutic anticoagulants down to 0.53 on medication nonadherence. Current
conditions and active therapies come out well. Prior conditions and adherence
don't. Run your own evaluation instead of inheriting ours, and go in expecting
at least one variable you care about to land in the bad group.

Keep an eye on that last row, too. A keyword baseline got 0.58. If a model only
beats regular expressions by a few points on the variable you care about, say so
before anyone builds a pipeline around it.

## What's in here

| File | |
|---|---|
| `variables.py` | your variables and their prompt descriptions; start here |
| `01_extract_prompted.py` | notes in, predictions out, no training |
| `02_score.py` | agreement statistics for either path |
| `03_finetune.py` | trains one encoder per variable |
| `04_predict_finetuned.py` | runs those checkpoints over new notes |
| `serve.sh` | starts a local vLLM endpoint |
| `data/` | 12 synthetic notes and labels, written by hand for this repo |

The example notes are made up. There's no real patient data in here and no text
from MIMIC-IV or anywhere else.

## Citing

Richardson, R., et al. *Large Language Models for Electronic Health Records.*
Society of Actuaries Research Institute, Project AIT183, 2026.
