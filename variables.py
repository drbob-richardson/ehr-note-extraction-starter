"""The variables this starter kit extracts.

Each entry is (column_name, display_name, description_used_in_the_prompt).

The description is the only thing the prompted model sees, so it is worth
editing carefully. Keep it concrete, name the thing a clinician would write,
and do not ask the model to infer. "diabetes mellitus" works; "poor metabolic
health" does not.

To extract your own variables, edit this list. Nothing else needs to change.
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
