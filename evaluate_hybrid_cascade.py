import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score
)

# ============================================================
# KONFIGURASI FILE
# ============================================================

GT_FILE = "ground_truth_session.csv"
CASCADE_FILE = "hybrid_cascade_decision.csv"

EVALUATION_FILE = "hybrid_cascade_evaluation_final.csv"
METRICS_FILE = "hybrid_cascade_metrics_final.csv"
CM_FILE = "hybrid_cascade_confusion_matrix.csv"
TP_TN_FP_FN_FILE = "hybrid_cascade_tp_tn_fp_fn.csv"
UNKNOWN_FILE = "unknown_cascade_analysis.csv"


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 75)
print("EVALUASI FINAL HYBRID CASCADE")
print("=" * 75)

gt = pd.read_csv(GT_FILE)
cascade = pd.read_csv(CASCADE_FILE)

print("\nGround Truth file :", GT_FILE)
print("Cascade file     :", CASCADE_FILE)

print("\nJumlah Ground Truth :", len(gt))
print("Jumlah Cascade      :", len(cascade))


# ============================================================
# NORMALISASI HYBRID KEY
# ============================================================

gt["Hybrid_Key"] = (
    gt["Hybrid_Key"]
    .astype(str)
    .str.strip()
)

cascade["Hybrid_Key"] = (
    cascade["Hybrid_Key"]
    .astype(str)
    .str.strip()
)


# ============================================================
# CEK DUPLIKAT
# ============================================================

print("\n" + "=" * 75)
print("PEMERIKSAAN DATA")
print("=" * 75)

print(
    "\nDuplicate Ground Truth :",
    gt["Hybrid_Key"].duplicated().sum()
)

print(
    "Duplicate Cascade      :",
    cascade["Hybrid_Key"].duplicated().sum()
)


# ============================================================
# MERGE DENGAN GROUND TRUTH
# ============================================================

eval_df = pd.merge(
    gt[
        [
            "Hybrid_Key",
            "Ground_Truth_Label",
            "Ground_Truth"
        ]
    ],
    cascade,
    on="Hybrid_Key",
    how="inner"
)

print("\nGround Truth session :", len(gt))
print("Cascade session     :", len(cascade))
print("Session dievaluasi  :", len(eval_df))
print(
    "Session tanpa GT    :",
    len(cascade) - len(eval_df)
)


# ============================================================
# NORMALISASI LABEL
# ============================================================

eval_df["Ground_Truth"] = (
    eval_df["Ground_Truth"]
    .astype(str)
    .str.strip()
)

eval_df["Ground_Truth_Label"] = (
    eval_df["Ground_Truth_Label"]
    .astype(str)
    .str.strip()
)

eval_df["Hybrid_Detection"] = (
    eval_df["Hybrid_Detection"]
    .astype(str)
    .str.strip()
)

eval_df["RF_Detection"] = (
    eval_df["RF_Detection"]
    .astype(str)
    .str.strip()
)

eval_df["Snort_Detection"] = (
    eval_df["Snort_Detection"]
    .astype(str)
    .str.strip()
)


# ============================================================
# DISTRIBUSI GROUND TRUTH
# ============================================================

print("\n" + "=" * 75)
print("GROUND TRUTH EVALUASI")
print("=" * 75)

print(
    eval_df["Ground_Truth"]
    .value_counts()
    .to_string()
)


# ============================================================
# FUNCTION EVALUASI
# ============================================================

def evaluate_binary(name, y_true, y_pred):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=["Normal", "Attack"]
    )

    tn, fp, fn, tp = cm.ravel()

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        pos_label="Attack",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        pos_label="Attack",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        pos_label="Attack",
        zero_division=0
    )

    balanced_accuracy = balanced_accuracy_score(
        y_true,
        y_pred
    )

    fpr = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0
    )

    print("\n" + "=" * 75)
    print(name)
    print("=" * 75)

    print("\nConfusion Matrix")
    print("                 Pred Normal   Pred Attack")
    print(
        f"Actual Normal       {tn:<12} {fp:<12}"
    )
    print(
        f"Actual Attack       {fn:<12} {tp:<12}"
    )

    print("\nTP :", tp)
    print("TN :", tn)
    print("FP :", fp)
    print("FN :", fn)

    print("\nAccuracy            :", round(accuracy, 6))
    print("Precision           :", round(precision, 6))
    print("Recall / DR         :", round(recall, 6))
    print("F1-Score            :", round(f1, 6))
    print("False Positive Rate :", round(fpr, 6))
    print(
        "Balanced Accuracy   :",
        round(balanced_accuracy, 6)
    )

    return {
        "Model": name,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Detection_Rate": recall,
        "F1_Score": f1,
        "False_Positive_Rate": fpr,
        "Balanced_Accuracy": balanced_accuracy
    }


# ============================================================
# EVALUASI SNORT
# ============================================================

# Snort:
# Attack   = terdapat alert
# No Alert = tidak terdapat alert
#
# Untuk evaluasi biner:
# No Alert -> Normal
# Attack   -> Attack

snort_binary = eval_df[
    "Snort_Detection"
].apply(
    lambda x:
        "Attack"
        if x == "Attack"
        else "Normal"
)


# ============================================================
# EVALUASI RF
# ============================================================

rf_binary = eval_df[
    "RF_Detection"
].apply(
    lambda x:
        "Attack"
        if x == "Attack"
        else "Normal"
)


# ============================================================
# EVALUASI HYBRID CASCADE
# ============================================================

hybrid_binary = eval_df[
    "Hybrid_Detection"
].apply(
    lambda x:
        "Attack"
        if x == "Attack"
        else "Normal"
)


# ============================================================
# HASIL
# ============================================================

snort_result = evaluate_binary(
    "SNORT - TAHAP 1",
    eval_df["Ground_Truth"],
    snort_binary
)

rf_result = evaluate_binary(
    "RANDOM FOREST - TAHAP 2",
    eval_df["Ground_Truth"],
    rf_binary
)

hybrid_result = evaluate_binary(
    "HYBRID CASCADE - FINAL",
    eval_df["Ground_Truth"],
    hybrid_binary
)


# ============================================================
# CLASSIFICATION REPORT HYBRID
# ============================================================

print("\n" + "=" * 75)
print("CLASSIFICATION REPORT - HYBRID CASCADE")
print("=" * 75)

print(
    classification_report(
        eval_df["Ground_Truth"],
        hybrid_binary,
        labels=["Normal", "Attack"],
        zero_division=0
    )
)


# ============================================================
# CONFUSION MATRIX HYBRID
# ============================================================

hybrid_cm = confusion_matrix(
    eval_df["Ground_Truth"],
    hybrid_binary,
    labels=["Normal", "Attack"]
)

cm_df = pd.DataFrame(
    hybrid_cm,
    index=["Actual Normal", "Actual Attack"],
    columns=["Pred Normal", "Pred Attack"]
)

cm_df.to_csv(CM_FILE)


# ============================================================
# TP TN FP FN HYBRID
# ============================================================

tp_tn_fp_fn_df = pd.DataFrame([
    {
        "Model": "Hybrid Cascade",
        "TP": hybrid_result["TP"],
        "TN": hybrid_result["TN"],
        "FP": hybrid_result["FP"],
        "FN": hybrid_result["FN"]
    }
])

tp_tn_fp_fn_df.to_csv(
    TP_TN_FP_FN_FILE,
    index=False
)


# ============================================================
# METRICS SEMUA KOMPONEN
# ============================================================

metrics_df = pd.DataFrame([
    snort_result,
    rf_result,
    hybrid_result
])

metrics_df.to_csv(
    METRICS_FILE,
    index=False
)


# ============================================================
# ANALISIS TAHAP CASCADE
# ============================================================

print("\n" + "=" * 75)
print("ANALISIS TAHAP CASCADE")
print("=" * 75)

snort_alert = eval_df[
    eval_df["Snort_Detection"] == "Attack"
]

snort_no_alert = eval_df[
    eval_df["Snort_Detection"] == "No Alert"
]

print(
    "\nSession terdeteksi Snort :",
    len(snort_alert)
)

print(
    "Session tidak terdeteksi Snort :",
    len(snort_no_alert)
)


# ============================================================
# SERANGAN YANG LOLOS SNORT
# ============================================================

missed_snort = eval_df[
    (eval_df["Ground_Truth"] == "Attack")
    &
    (eval_df["Snort_Detection"] == "No Alert")
]

rf_saved = missed_snort[
    missed_snort["RF_Detection"] == "Attack"
]

rf_failed = missed_snort[
    missed_snort["RF_Detection"] == "Normal"
]

print(
    "\nAttack yang lolos Snort :",
    len(missed_snort)
)

print(
    "Berhasil dideteksi RF   :",
    len(rf_saved)
)

print(
    "Tetap gagal dideteksi   :",
    len(rf_failed)
)


# ============================================================
# DR RF PADA TRAFIK YANG LOLOS SNORT
# ============================================================

if len(missed_snort) > 0:

    dr_rf_after_snort = (
        len(rf_saved)
        / len(missed_snort)
    )

else:

    dr_rf_after_snort = 0


print(
    "\nDetection Rate RF terhadap attack",
    "yang lolos Snort :",
    round(dr_rf_after_snort, 6)
)


# ============================================================
# ANALISIS UNKNOWN ATTACK
# ============================================================

unknown = eval_df[
    eval_df["Ground_Truth_Label"] == "Unknown"
].copy()

print("\n" + "=" * 75)
print("ANALISIS UNKNOWN ATTACK")
print("=" * 75)

print("\nJumlah Unknown :", len(unknown))

print("\nSnort:")
print(
    unknown["Snort_Detection"]
    .value_counts()
    .to_string()
)

print("\nRandom Forest:")
print(
    unknown["RF_Detection"]
    .value_counts()
    .to_string()
)

print("\nHybrid:")
print(
    unknown["Hybrid_Detection"]
    .value_counts()
    .to_string()
)


# Simpan analisis Unknown

unknown.to_csv(
    UNKNOWN_FILE,
    index=False
)


# ============================================================
# ANALISIS UNKNOWN YANG LOLOS SNORT
# ============================================================

unknown_missed_snort = unknown[
    unknown["Snort_Detection"] == "No Alert"
]

unknown_rf_attack = unknown_missed_snort[
    unknown_missed_snort["RF_Detection"] == "Attack"
]

unknown_rf_normal = unknown_missed_snort[
    unknown_missed_snort["RF_Detection"] == "Normal"
]

print(
    "\nUnknown tanpa alert Snort :",
    len(unknown_missed_snort)
)

print(
    "Unknown ditangkap RF      :",
    len(unknown_rf_attack)
)

print(
    "Unknown gagal RF          :",
    len(unknown_rf_normal)
)

if len(unknown_missed_snort) > 0:

    unknown_dr = (
        len(unknown_rf_attack)
        / len(unknown_missed_snort)
    )

else:

    unknown_dr = 0

print(
    "DR RF pada Unknown lolos Snort :",
    round(unknown_dr, 6)
)


# ============================================================
# CROSS TAB
# ============================================================

print("\n" + "=" * 75)
print("CROSS TAB GROUND TRUTH vs HYBRID")
print("=" * 75)

print(
    pd.crosstab(
        eval_df["Ground_Truth"],
        hybrid_binary
    ).to_string()
)


# ============================================================
# SIMPAN DATA EVALUASI
# ============================================================

eval_df["Snort_Binary_Evaluation"] = snort_binary
eval_df["RF_Binary_Evaluation"] = rf_binary
eval_df["Hybrid_Binary_Evaluation"] = hybrid_binary

eval_df.to_csv(
    EVALUATION_FILE,
    index=False
)


# ============================================================
# SELESAI
# ============================================================

print("\n" + "=" * 75)
print("EVALUASI FINAL SELESAI")
print("=" * 75)

print("\nFile hasil:")
print("-", EVALUATION_FILE)
print("-", METRICS_FILE)
print("-", CM_FILE)
print("-", TP_TN_FP_FN_FILE)
print("-", UNKNOWN_FILE)
