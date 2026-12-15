"""The variables we pull out of each note.

Each entry is (column_name, display_name, description_the_model_sees).

That third field is the only thing the prompted model ever reads about your
variable, so it's worth fussing over. Be concrete, and use the words a
clinician would actually write in a note. "diabetes mellitus" works. "poor
metabolic health" gets you noise, because nobody writes that down.

Want different variables? Edit this list. Nothing else has to change.
"""

VARIABLES = [
    ("dx_dialysis",             "Dialysis dependence",
     "dialysis dependence (chronic renal replacement therapy)"),
    ("rx_anticoag_therapeutic", "Therapeutic anticoagulant",
     "treatment with a therapeutic oral anticoagulant such as warfarin or apixaban"),
    ("rx_statin",               "Statin",
     "treatment with a statin"),
    ("dx_diabetes",             "Diabetes mellitus",
     "diabetes mellitus"),
    ("dx_heart_failure",        "Heart failure",
     "heart failure"),
    ("dx_ckd_esrd",             "Chronic kidney disease / ESRD",
     "chronic kidney disease or end-stage renal disease"),
    ("dx_copd",                 "COPD",
     "chronic obstructive pulmonary disease"),
    ("dx_metastatic_cancer",    "Metastatic cancer",
     "metastatic cancer"),
    ("dx_hospice_palliative",   "Hospice or palliative care",
     "hospice or palliative care involvement"),
    ("dx_nonadherence",         "Medication nonadherence",
     "medication nonadherence or noncompliance"),
]

COLUMNS = [c for c, _, _ in VARIABLES]
DISPLAY = {c: n for c, n, _ in VARIABLES}
DESCRIPTION = {c: d for c, _, d in VARIABLES}

# The three labels a model may return.
POSITIVE = "positive"
NEGATIVE = "negative"
NOT_PRESENT = "not_present"
LABELS = (POSITIVE, NEGATIVE, NOT_PRESENT)
