"""Write the report's numbers as LaTeX macros, so the report always matches the notebook.

Usage (from the repository root):
    python report/make_numbers.py results.json report/numbers.tex
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

r = json.loads(Path(sys.argv[1]).read_text())
out: list[str] = []


def m(name: str, value: object) -> None:
    out.append(f"\\newcommand{{\\{name}}}{{{value}}}")


def n(x: int) -> str:
    return f"{x:,}"


def p(x: float) -> str:
    return f"{100 * x:.2f}\\%"


m("RawRows", n(r["raw_shape"][0]))
m("RawCols", r["raw_shape"][1])
m("DupRows", n(r["duplicate_rows_removed"]))
m("ConstCols", ", ".join("\\texttt{" + c.replace("_", "\\_") + "}" for c in r["constant_columns_dropped"]) or "none")
m("NConstCols", len(r["constant_columns_dropped"]))
m("Patients", n(r["unique_patients"]))
m("RepeatRows", n(r["repeated_patient_rows"]))
neg, pos = r["target_counts"]["0"], r["target_counts"]["1"]
m("NegCount", n(neg))
m("PosCount", n(pos))
m("PosRate", p(pos / (pos + neg)))
mp = r["missing_percent"]
m("MissWeight", f"{mp['weight']:.2f}\\%")
m("MissSpecialty", f"{mp.get('medical_specialty', 0):.2f}\\%")
m("MissPayer", f"{mp.get('payer_code', 0):.2f}\\%")
hr = r["hypothesis_rates"]
for k, word in zip(["0", "1", "2", "3", "4", "5"], ["Zero", "One", "Two", "Three", "Four", "Five"]):
    m(f"HypRate{word}", p(hr[k]["rate"]))
    m(f"HypN{word}", n(hr[k]["n"]))
m("Spearman", f"{r['spearman_inpatient_target']:.3f}")
dc = r["derived_corr_with_target"]
m("CorrTotalVisits", f"{dc['total_prior_visits']:.3f}")
m("CorrActiveMeds", f"{dc['n_active_meds']:.3f}")
m("CorrMedChanges", f"{dc['n_med_changes']:.3f}")
m("NNum", r["n_num_features"])
m("NCat", r["n_cat_features"])
m("NFeat", r["train_shape"][1])
m("TrainRows", n(r["train_shape"][0]))
m("TestRows", n(r["test_shape"][0]))
m("TrainPos", p(r["train_pos_rate"]))
m("TestPos", p(r["test_pos_rate"]))
m("Overlap", r["patient_overlap"])
m("BestDepth", r["best_depth"])
base, tree = r["metrics"]
for key, name in [("accuracy", "Acc"), ("precision", "Prec"), ("recall", "Rec"), ("f1", "Fone"), ("roc_auc", "Auc")]:
    m(f"Base{name}", f"{base[key]:.3f}")
    m(f"Tree{name}", f"{tree[key]:.3f}")
(tn, fp), (fn, tp) = r["confusion_matrix"]
m("TN", n(tn)); m("FP", n(fp)); m("FN", n(fn)); m("TP", n(tp))
m("ActualPos", n(fn + tp)); m("PredPos", n(fp + tp))
rows = []
for row in r["cv_table"]:
    best = row["max_depth"] == r["best_depth"]
    cells = [str(row["max_depth"]), f"{row['f1']:.3f}", f"{row['f1_std']:.3f}", f"{row['precision']:.3f}",
             f"{row['recall']:.3f}", f"{row['roc_auc']:.3f}"]
    if best:
        cells = [f"\\textbf{{{c}}}" for c in cells]
    rows.append(" & ".join(cells) + r" \\")
m("CVRows", "\n".join(rows))
oi = r["outliers_iqr"]
m("OutInpatient", n(oi["number_inpatient"]))
m("OutEmergency", n(oi["number_emergency"]))
m("OutOutpatient", n(oi["number_outpatient"]))
m("OutMeds", n(oi["num_medications"]))
top = list(r["top_features"].items())[:5]
m("TopFeatures", ", ".join(f"\\texttt{{{k.replace('_', chr(92) + '_')}}} ({v:.2f})" for k, v in top))

Path(sys.argv[2]).write_text("% Generated from results.json by report/make_numbers.py. Do not edit by hand.\n"
                             + "\n".join(out) + "\n")
print("wrote", sys.argv[2], len(out), "macros")
