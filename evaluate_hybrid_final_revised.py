
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# ============================================================
# 1. KONFIGURASI
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "hybrid_sessions_ground_truth_revised.csv"

OUTPUT_METRICS = BASE_DIR / "evaluation_metrics_comparison.csv"
OUTPUT_RF_CM = BASE_DIR / "confusion_matrix_rf.csv"
OUTPUT_SNORT_CM = BASE_DIR / "confusion_matrix_snort.csv"
OUTPUT_HYBRID_CM = BASE_DIR / "confusion_matrix_hybrid.csv"
OUTPUT_REPORT = BASE_DIR / "classification_report_hybrid.csv"
OUTPUT_AUDIT = BASE_DIR / "evaluation_audit.csv"

LABELS = ["Normal", "Attack"]


# ============================================================
# 2. MEMBACA DATA
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"File tidak ditemukan: {INPUT_FILE}\n"
        "Pastikan script berada satu folder dengan file CSV."
    )

df = pd.read_csv(INPUT_FILE)

print("=" * 60)
print("EVALUASI HYBRID INTRUSION DETECTION SYSTEM")
print("=" * 60)

print("\nJumlah baris data:", len(df))
print("\nKolom yang tersedia:")
print(df.columns.tolist())


# ============================================================
# 3. MEMERIKSA KOLOM WAJIB
# ============================================================

required_columns = [
    "Ground_Truth_Binary",
    "RF_Binary_Prediction",
    "Snort_Binary_Prediction",
    "Hybrid_Binary_Prediction"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        "Kolom berikut tidak ditemukan:\n"
        + "\n".join(missing_columns)
        + "\nPeriksa kembali file hybrid_sessions_ground_truth_revised.csv."
    )


# ============================================================
# 4. NORMALISASI LABEL
# ============================================================

def normalize_binary(value):
    if pd.isna(value):
        return np.nan

    value = str(value).strip().lower()

    mapping = {
        "normal": "Normal",
        "benign": "Normal",
        "no_alert": "Normal",
        "no alert": "Normal",
        "attack": "Attack",
        "attacked": "Attack",
        "malicious": "Attack"
    }

    return mapping.get(value, np.nan)


evaluation_columns = [
    "Ground_Truth_Binary",
    "RF_Binary_Prediction",
    "Snort_Binary_Prediction",
    "Hybrid_Binary_Prediction"
]

for col in evaluation_columns:
    df[col] = df[col].apply(normalize_binary)


# ============================================================
# 5. MENYIAPKAN DATA EVALUASI
# ============================================================

# Hanya menggunakan baris dengan seluruh label evaluasi tersedia.
evaluation_data = df.dropna(subset=evaluation_columns).copy()

if evaluation_data.empty:
    raise ValueError(
        "Tidak ada data evaluasi yang valid. "
        "Periksa isi kolom Ground Truth dan Prediction."
    )

y_true = evaluation_data["Ground_Truth_Binary"]

predictions = {
    "Random Forest": evaluation_data["RF_Binary_Prediction"],
    "Snort": evaluation_data["Snort_Binary_Prediction"],
    "Hybrid IDS": evaluation_data["Hybrid_Binary_Prediction"]
}

print("\nJumlah data yang dievaluasi:", len(evaluation_data))
print("\nDistribusi Ground Truth:")
print(y_true.value_counts())


# ============================================================
# 6. FUNGSI MENGHITUNG METRIK
# ============================================================

def calculate_metrics(y_true, y_pred, model_name):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS
    )

    # Susunan matriks:
    # [[TN, FP],
    #  [FN, TP]]

    tn, fp, fn, tp = cm.ravel()

    accuracy = accuracy_score(y_true, y_pred)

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

    detection_rate = (
        tp / (tp + fn) if (tp + fn) > 0 else 0
    )

    false_positive_rate = (
        fp / (fp + tn) if (fp + tn) > 0 else 0
    )

    metrics = {
        "Model": model_name,
        "Total_Data": len(y_true),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "Detection_Rate": detection_rate,
        "False_Positive_Rate": false_positive_rate
    }

    return metrics, cm


# ============================================================
# 7. EVALUASI RF, SNORT, DAN HYBRID IDS
# ============================================================

all_metrics = []

for model_name, y_pred in predictions.items():

    metrics, cm = calculate_metrics(
        y_true,
        y_pred,
        model_name
    )

    all_metrics.append(metrics)

    cm_df = pd.DataFrame(
        cm,
        index=["Actual_Normal", "Actual_Attack"],
        columns=["Predicted_Normal", "Predicted_Attack"]
    )

    if model_name == "Random Forest":
        cm_df.to_csv(OUTPUT_RF_CM)

    elif model_name == "Snort":
        cm_df.to_csv(OUTPUT_SNORT_CM)

    elif model_name == "Hybrid IDS":
        cm_df.to_csv(OUTPUT_HYBRID_CM)


# ============================================================
# 8. MENYIMPAN PERBANDINGAN METRIK
# ============================================================

metrics_df = pd.DataFrame(all_metrics)

metrics_df.to_csv(
    OUTPUT_METRICS,
    index=False
)


# ============================================================
# 9. CLASSIFICATION REPORT HYBRID IDS
# ============================================================

hybrid_prediction = predictions["Hybrid IDS"]

report = classification_report(
    y_true,
    hybrid_prediction,
    labels=LABELS,
    target_names=LABELS,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(OUTPUT_REPORT)


# ============================================================
# 10. AUDIT DATA EVALUASI
# ============================================================

audit = {
    "Total_Input_Rows": len(df),
    "Valid_Evaluation_Rows": len(evaluation_data),
    "Excluded_Rows": len(df) - len(evaluation_data),
    "Ground_Truth_Normal": int(
        (y_true == "Normal").sum()
    ),
    "Ground_Truth_Attack": int(
        (y_true == "Attack").sum()
    )
}

audit_df = pd.DataFrame(
    list(audit.items()),
    columns=["Item", "Value"]
)

audit_df.to_csv(
    OUTPUT_AUDIT,
    index=False
)


# ============================================================
# 11. MENAMPILKAN HASIL
# ============================================================

print("\n" + "=" * 60)
print("HASIL PERBANDINGAN EVALUASI")
print("=" * 60)

print(
    metrics_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n" + "=" * 60)
print("CONFUSION MATRIX HYBRID IDS")
print("=" * 60)

print(
    pd.DataFrame(
        confusion_matrix(
            y_true,
            hybrid_prediction,
            labels=LABELS
        ),
        index=["Actual_Normal", "Actual_Attack"],
        columns=["Predicted_Normal", "Predicted_Attack"]
    )
)

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT HYBRID IDS")
print("=" * 60)

print(classification_report(
    y_true,
    hybrid_prediction,
    labels=LABELS,
    target_names=LABELS,
    zero_division=0
))

print("\nFile hasil evaluasi berhasil dibuat:")
print("-", OUTPUT_METRICS.name)
print("-", OUTPUT_RF_CM.name)
print("-", OUTPUT_SNORT_CM.name)
print("-", OUTPUT_HYBRID_CM.name)
print("-", OUTPUT_REPORT.name)
print("-", OUTPUT_AUDIT.name)
