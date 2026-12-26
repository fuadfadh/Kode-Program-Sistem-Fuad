import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ============================================================
# FILE
# ============================================================

GT_FILE = "ground_truth_session.csv"
HYBRID_FILE = "hybrid_sessions_union.csv"
OUTPUT_FILE = "hybrid_evaluation_final.csv"


# ============================================================
# FUNCTION PEMBUAT HYBRID KEY
# ============================================================

def make_hybrid_key(row, src_ip, src_port, dst_ip, dst_port, protocol):

    endpoint1 = f"{str(row[src_ip]).strip()}|{str(row[src_port]).strip()}"
    endpoint2 = f"{str(row[dst_ip]).strip()}|{str(row[dst_port]).strip()}"

    return (
        "|".join(sorted([endpoint1, endpoint2]))
        + "|"
        + str(row[protocol]).strip()
    )


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("EVALUASI HYBRID IDS - FINAL")
print("=" * 70)

gt = pd.read_csv(GT_FILE)
hybrid = pd.read_csv(HYBRID_FILE)


# ============================================================
# NORMALISASI HYBRID KEY
# ============================================================

gt["Hybrid_Key"] = gt["Hybrid_Key"].astype(str).str.strip()
hybrid["Hybrid_Key"] = hybrid["Hybrid_Key"].astype(str).str.strip()


# ============================================================
# CEK DUPLICATE
# ============================================================

print("\n" + "=" * 70)
print("PEMERIKSAAN DATA")
print("=" * 70)

print("\nGround Truth:")
print("Jumlah baris :", len(gt))
print("Hybrid_Key unik :", gt["Hybrid_Key"].nunique())

print("\nHybrid Union:")
print("Jumlah baris :", len(hybrid))
print("Hybrid_Key unik :", hybrid["Hybrid_Key"].nunique())

print("\nDuplicate Ground Truth :",
      gt["Hybrid_Key"].duplicated().sum())

print("Duplicate Hybrid Union :",
      hybrid["Hybrid_Key"].duplicated().sum())


# ============================================================
# CEK GROUND TRUTH
# ============================================================

print("\n" + "=" * 70)
print("DISTRIBUSI GROUND TRUTH")
print("=" * 70)

print("\nMulticlass:")
print(
    gt["Ground_Truth_Label"]
    .value_counts()
    .to_string()
)

print("\nBinary:")
print(
    gt["Ground_Truth"]
    .value_counts()
    .to_string()
)


# ============================================================
# CEK NORMAL DAN ATTACK
# ============================================================

print("\n" + "=" * 70)
print("GROUND TRUTH BINARY")
print("=" * 70)

gt_attack = set(
    gt.loc[
        gt["Ground_Truth"] == "Attack",
        "Hybrid_Key"
    ]
)

gt_normal = set(
    gt.loc[
        gt["Ground_Truth"] == "Normal",
        "Hybrid_Key"
    ]
)

print("\nGround Truth Attack :", len(gt_attack))
print("Ground Truth Normal :", len(gt_normal))
print("Total :", len(gt_attack) + len(gt_normal))


# ============================================================
# CEK MATCH GROUND TRUTH VS HYBRID
# ============================================================

hybrid_keys = set(hybrid["Hybrid_Key"])

gt_keys = set(gt["Hybrid_Key"])

matched_keys = gt_keys & hybrid_keys
missing_keys = gt_keys - hybrid_keys
extra_keys = hybrid_keys - gt_keys

print("\n" + "=" * 70)
print("PEMERIKSAAN GROUND TRUTH VS HYBRID")
print("=" * 70)

print("\nGround Truth Key :", len(gt_keys))
print("Hybrid Key      :", len(hybrid_keys))
print("Match           :", len(matched_keys))
print("GT tidak ada di Hybrid :", len(missing_keys))
print("Hybrid tidak ada di GT :", len(extra_keys))


# ============================================================
# TAMPILKAN KEY YANG HILANG
# ============================================================

if missing_keys:

    print("\n" + "=" * 70)
    print("GROUND TRUTH YANG TIDAK DITEMUKAN DI HYBRID")
    print("=" * 70)

    for key in sorted(missing_keys):
        print(key)


# ============================================================
# TAMPILKAN EXTRA HYBRID
# ============================================================

if extra_keys:

    print("\n" + "=" * 70)
    print("HYBRID SESSION TANPA GROUND TRUTH")
    print("=" * 70)

    for key in sorted(extra_keys):
        row = hybrid[
            hybrid["Hybrid_Key"] == key
        ]

        print(
            key,
            "| Match_Status =",
            row["Match_Status"].iloc[0]
        )


# ============================================================
# MERGE
# ============================================================

eval_df = pd.merge(
    gt[
        [
            "Hybrid_Key",
            "Ground_Truth_Label",
            "Ground_Truth"
        ]
    ],
    hybrid,
    on="Hybrid_Key",
    how="inner"
)


# ============================================================
# CEK HASIL MERGE
# ============================================================

print("\n" + "=" * 70)
print("DATA EVALUASI")
print("=" * 70)

print("\nGround Truth session :", len(gt))
print("Hybrid session       :", len(hybrid))
print("Session dievaluasi   :", len(eval_df))
print("Session tanpa GT     :", len(hybrid) - len(eval_df))


# ============================================================
# NORMALISASI PREDIKSI
# ============================================================

eval_df["RF_Prediction"] = (
    eval_df["RF_Prediction"]
    .fillna("Normal")
    .astype(str)
    .str.strip()
)

eval_df["Snort_Label"] = (
    eval_df["Snort_Label"]
    .fillna("Normal")
    .astype(str)
    .str.strip()
)


# ============================================================
# RF BINARY
# ============================================================

eval_df["RF_Binary"] = eval_df[
    "RF_Prediction"
].apply(
    lambda x:
        "Normal"
        if x == "Normal"
        else "Attack"
)


# ============================================================
# SNORT BINARY
# ============================================================

eval_df["Snort_Binary"] = eval_df[
    "Snort_Label"
].apply(
    lambda x:
        "Normal"
        if x == "Normal"
        else "Attack"
)


# ============================================================
# HYBRID BINARY
# ============================================================

eval_df["Hybrid_Binary"] = eval_df.apply(
    lambda row:
        "Attack"
        if (
            row["RF_Binary"] == "Attack"
            or
            row["Snort_Binary"] == "Attack"
        )
        else "Normal",
    axis=1
)


# ============================================================
# FUNCTION EVALUATION
# ============================================================

def evaluate(name, y_true, y_pred):

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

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

    fpr = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0
    )

    detection_rate = recall

    print("\nConfusion Matrix")

    print(
        "                 Pred Normal   Pred Attack"
    )

    print(
        f"Actual Normal       {tn:<12} {fp:<12}"
    )

    print(
        f"Actual Attack       {fn:<12} {tp:<12}"
    )

    print("\nTP =", tp)
    print("TN =", tn)
    print("FP =", fp)
    print("FN =", fn)

    print("\nAccuracy            :", round(accuracy, 6))
    print("Precision           :", round(precision, 6))
    print("Recall              :", round(recall, 6))
    print("Detection Rate      :", round(detection_rate, 6))
    print("F1-Score            :", round(f1, 6))
    print("False Positive Rate :", round(fpr, 6))

    return {
        "Model": name,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Detection_Rate": detection_rate,
        "F1_Score": f1,
        "False_Positive_Rate": fpr
    }


# ============================================================
# EVALUASI
# ============================================================

results = []

results.append(
    evaluate(
        "RANDOM FOREST",
        eval_df["Ground_Truth"],
        eval_df["RF_Binary"]
    )
)

results.append(
    evaluate(
        "SNORT",
        eval_df["Ground_Truth"],
        eval_df["Snort_Binary"]
    )
)

results.append(
    evaluate(
        "HYBRID IDS",
        eval_df["Ground_Truth"],
        eval_df["Hybrid_Binary"]
    )
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

for name, prediction_column in [
    ("RANDOM FOREST", "RF_Binary"),
    ("SNORT", "Snort_Binary"),
    ("HYBRID IDS", "Hybrid_Binary")
]:

    print("\n" + "=" * 70)
    print("CLASSIFICATION REPORT -", name)
    print("=" * 70)

    print(
        classification_report(
            eval_df["Ground_Truth"],
            eval_df[prediction_column],
            labels=["Normal", "Attack"],
            zero_division=0
        )
    )


# ============================================================
# HASIL PERBANDINGAN
# ============================================================

result_df = pd.DataFrame(results)

print("\n" + "=" * 70)
print("PERBANDINGAN HASIL")
print("=" * 70)

print(
    result_df[
        [
            "Model",
            "TP",
            "TN",
            "FP",
            "FN",
            "Accuracy",
            "Precision",
            "Recall",
            "F1_Score",
            "False_Positive_Rate"
        ]
    ].to_string(index=False)
)


# ============================================================
# SIMPAN HASIL
# ============================================================

eval_df.to_csv(
    OUTPUT_FILE,
    index=False
)

result_df.to_csv(
    "hybrid_metrics_comparison.csv",
    index=False
)


# ============================================================
# SELESAI
# ============================================================

print("\n" + "=" * 70)
print("EVALUASI SELESAI")
print("=" * 70)

print("\nFile detail:")
print(OUTPUT_FILE)

print("\nFile metrik:")
print("hybrid_metrics_comparison.csv")
