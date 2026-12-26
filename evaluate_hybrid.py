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
# LOAD DATA
# ============================================================

df = pd.read_csv("hybrid_decision.csv")

# Hanya session yang memiliki ground truth
eval_df = df[df["Label_RF"].notna()].copy()

print("=" * 70)
print("EVALUASI HYBRID IDS")
print("=" * 70)

print("\nJumlah seluruh session :", len(df))
print("Session dengan ground truth :", len(eval_df))
print("Session tanpa ground truth :", df["Label_RF"].isna().sum())

# ============================================================
# BINARY GROUND TRUTH
# ============================================================

def binary_label(label):
    if label == "Normal":
        return "Normal"
    else:
        return "Attack"


eval_df["Ground_Truth"] = eval_df["Label_RF"].apply(binary_label)

# ============================================================
# BINARY PREDICTION RF
# ============================================================

eval_df["RF_Binary"] = eval_df["RF_Detection"]

# ============================================================
# BINARY PREDICTION SNORT
# ============================================================

# Jika Snort tidak memiliki alert -> Normal
# Jika Snort memiliki alert -> Attack

eval_df["Snort_Binary"] = eval_df["Snort_Detection"]

# ============================================================
# BINARY PREDICTION HYBRID
# ============================================================

eval_df["Hybrid_Binary"] = eval_df["Hybrid_Detection"]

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

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    detection_rate = recall

    print("\nConfusion Matrix")
    print("                 Pred Normal   Pred Attack")
    print("Actual Normal       ", tn, "          ", fp)
    print("Actual Attack       ", fn, "          ", tp)

    print("\nTP =", tp)
    print("TN =", tn)
    print("FP =", fp)
    print("FN =", fn)

    print("\nAccuracy       :", round(accuracy, 6))
    print("Precision      :", round(precision, 6))
    print("Recall         :", round(recall, 6))
    print("Detection Rate :", round(detection_rate, 6))
    print("F1-Score       :", round(f1, 6))
    print("False Positive Rate :", round(fpr, 6))

# ============================================================
# EVALUATION
# ============================================================

evaluate(
    "RANDOM FOREST",
    eval_df["Ground_Truth"],
    eval_df["RF_Binary"]
)

evaluate(
    "SNORT",
    eval_df["Ground_Truth"],
    eval_df["Snort_Binary"]
)

evaluate(
    "HYBRID",
    eval_df["Ground_Truth"],
    eval_df["Hybrid_Binary"]
)

# ============================================================
# CLASSIFICATION REPORT RF
# ============================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT - RANDOM FOREST")
print("=" * 70)

print(
    classification_report(
        eval_df["Ground_Truth"],
        eval_df["RF_Binary"],
        labels=["Normal", "Attack"],
        zero_division=0
    )
)

# ============================================================
# CLASSIFICATION REPORT SNORT
# ============================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT - SNORT")
print("=" * 70)

print(
    classification_report(
        eval_df["Ground_Truth"],
        eval_df["Snort_Binary"],
        labels=["Normal", "Attack"],
        zero_division=0
    )
)

# ============================================================
# CLASSIFICATION REPORT HYBRID
# ============================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT - HYBRID")
print("=" * 70)

print(
    classification_report(
        eval_df["Ground_Truth"],
        eval_df["Hybrid_Binary"],
        labels=["Normal", "Attack"],
        zero_division=0
    )
)

# ============================================================
# SAVE EVALUATION DATA
# ============================================================

eval_df.to_csv(
    "hybrid_evaluation_binary.csv",
    index=False
)

print("\nFile hasil:")
print("hybrid_evaluation_binary.csv")
