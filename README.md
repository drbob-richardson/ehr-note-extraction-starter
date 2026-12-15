# EHR note extraction starter kit

Companion code for Society of Actuaries Project AIT183, *Large Language Models
for Electronic Health Records*.

Four short scripts for pulling variables such as "does this note document
diabetes" out of clinical notes. They read and write CSV files and have no
configuration beyond file paths. The aim is to get a team to a real result on
its own notes quickly.

The report has the study design, the per-variable results and the model
comparisons. This repository is only the process: what to run, in what order,
and what you need in place first.

## Which approach to use

There are two, and the choice depends on whether you have labeled data.

A prompted model answers a question about each note with no training at all,
and can be running in about an hour. Start here regardless of where you expect
to end up. It shows whether the information you want is written in your notes
before you spend anything on labeling, and it gives you something to compare
against later.

A fine-tuned encoder is trained on your own labeled notes, one model per
variable. It was the more accurate of the two in our study and is far cheaper to
run once trained, but it needs labeled training data and about two GPU-hours of
training per variable.

Both produce the same output format and are scored by the same script, so you
can compare them directly on your own data.

## Data

Two CSV files.

`notes.csv` needs `note_id` and `text`. Include `subject_id` as well if the same
patient can appear more than once, which is usually the case in claims-linked
data.

```
note_id,subject_id,text
SYN001,P001,"Discharge Summary. 64 year old admitted with cellulitis..."
```

`labels.csv` needs `note_id` and a 0/1 column for each variable, named to match
`variables.py`.

```
note_id,subject_id,dx_diabetes,rx_statin,dx_copd
SYN001,P001,1,1,0
```

A prompted run needs no training labels and 500 to 1,000 labeled notes to
evaluate against. Fine-tuning needs that same evaluation set plus a few thousand
labeled notes per variable.

Where the labels came from determines what you can claim from them. Labels taken
from claims or a problem list are a comparator rather than a reference standard.
When the model and the code disagree, either one can be wrong, since a code can
be correct about a condition the note never mentions. Labels produced by a
clinical reviewer reading the notes themselves are a reference standard, and
only then is "accuracy" the right word. This is why `02_score.py` reports
agreement statistics instead.

Reviewers should be able to record three values rather than two: documented
positive, explicitly negative, and not documented. Collapsing the third into the
second is a common source of misleading results, and it is why the scorer also
reports how often the model declined to answer.

Divide training and test data by patient rather than by note. If a patient has
three admissions and two fall in training while one falls in test, the test
score will be optimistic. Pass `--patient-col subject_id` and the script does
this for you.

## Hardware

Measured on NVIDIA L40S cards with 48 GB, per GPU:

| Task | Needs | Speed |
|---|---|---|
| Serve an 8B model | 1 GPU, 24 GB or more | about 1,000 notes/hour at 13 questions each |
| Serve a 27B model | 2 GPUs | about 370 notes/hour |
| Fine-tune one variable | 1 GPU, 40 GB or more | about 2 hours on 20,000 notes, 4,096-token window |
| Run a fine-tuned encoder | 1 GPU and 3 GB, or a laptop CPU for small jobs | about 100,000 notes/hour per variable |

A pilot on 1,000 notes needs one rented GPU for an afternoon. Fine-tuning
thirteen variables came to roughly 28 GPU-hours, which is one card over a long
weekend or four cards overnight. Everything after training is cheap enough to
ignore. Cloud rental is sufficient throughout, so there is no need to buy
hardware to find out whether this works.

## Privacy

Clinical notes are protected health information and cannot be sent to a
commercial model API unless your vendor agreement and your privacy office both
permit it in writing. Our own data use agreement prohibits it outright. This is
why every script here defaults to `localhost` and why the models are
open-weight.

A fine-tuned checkpoint has learned from your notes and carries the same
restrictions they do, so it should not be published or uploaded to a model hub.
De-identification may also have removed information you are counting on, so it
is worth checking that the fields you need survived it before planning around
them.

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

Once that works, point it at your own two files and edit `variables.py`. That
file holds the variable list and the one-line description of each that the model
is shown, and those descriptions matter more than anything else in the
repository. Use the words a clinician would write in the note. "diabetes
mellitus" works; "poor metabolic health" does not.

With labels and a GPU:

```bash
python 03_finetune.py --notes notes.csv --labels labels.csv \
                      --variable dx_diabetes --patient-col subject_id
python 04_predict_finetuned.py --notes notes.csv --out predictions_ft.csv
python 02_score.py --preds predictions_ft.csv --labels labels.csv --random
```

## Reading the output

Look at each variable on its own. A single average across variables will hide
the ones that are not working, and the spread between your best and worst
variable is likely to be wider than the difference between any two models.

Write a simple keyword search for a variable and score it the same way.
`02_score.py` will read any predictions file in the same format, so a regular
expression baseline costs very little to produce. If a model only modestly
outperforms it, that is worth knowing before anyone builds a pipeline.

Check the not-present rate alongside the agreement figures. A model that
declines to answer often can still look acceptable on the records where it does
answer, and the two numbers together describe how much of the work it is
actually doing.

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
