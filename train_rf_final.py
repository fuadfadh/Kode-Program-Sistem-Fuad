import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ============================================================
# 1. LOAD DATASET
# ============================================================

DATASET = "dataset_final.csv"

print("=" * 70)
print("RANDOM FOREST - DATASET FINAL")
print("=" * 70)

df = pd.read_csv(DATASET)

print(f"\nJumlah data   : {len(df)}")
print(f"Jumlah kolom  : {len(df.columns)}")

# ============================================================
# 2. CEK TARGET
# ============================================================

TARGET = "Label"

if TARGET not in df.columns:
    raise ValueError(f"Kolom target '{TARGET}' tidak ditemukan!")

print("\nDistribusi label:")
print(df[TARGET].value_counts())

# ============================================================
# 3. HAPUS KOLOM YANG TIDAK DIGUNAKAN
# ============================================================

# Kolom identitas / informasi yang tidak digunakan sebagai fitur
DROP_COLUMNS = [
    "Label",
    "Flow ID",
    "Src IP",
    "Dst IP",
    "Timestamp"
]

existing_drop = [col for col in DROP_COLUMNS if col in df.columns]

print("\nKolom yang dihapus:")
for col in existing_drop:
    print(f" - {col}")

X = df.drop(columns=existing_drop)
y = df[TARGET]

# ============================================================
# 4. CEK TIPE DATA
# ============================================================

print("\nTipe data fitur:")
print(X.dtypes.value_counts())

# ============================================================
# 5. KONVERSI KOLOM NON-NUMERIK
# ============================================================

# Random Forest membutuhkan fitur numerik.
# Kolom kategorikal akan diubah menggunakan one-hot encoding.

categorical_columns = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

if categorical_columns:
    print("\nKolom kategorikal:")
    for col in categorical_columns:
        print(f" - {col}")

    X = pd.get_dummies(
        X,
        columns=categorical_columns,
        drop_first=False
    )

# ============================================================
# 6. BERSIHKAN NILAI INFINITE / NaN
# ============================================================

X = X.replace([np.inf, -np.inf], np.nan)

if X.isna().sum().sum() > 0:
    print("\nDitemukan NaN setelah preprocessing.")
    print("NaN akan diisi dengan median masing-masing fitur.")

    X = X.fillna(X.median(numeric_only=True))

# Jika masih ada NaN
X = X.fillna(0)

# ============================================================
# 7. PASTIKAN SEMUA FITUR NUMERIK
# ============================================================

non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()

if non_numeric:
    print("\nKolom non-numerik yang masih tersisa:")
    print(non_numeric)

    raise ValueError(
        "Masih terdapat fitur non-numerik. "
        "Periksa dataset sebelum training."
    )

# ============================================================
# 8. TRAIN / TEST SPLIT
# ============================================================

print("\n" + "=" * 70)
print("TRAIN / TEST SPLIT")
print("=" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"Data training : {len(X_train)}")
print(f"Data testing  : {len(X_test)}")

print("\nDistribusi label training:")
print(y_train.value_counts())

print("\nDistribusi label testing:")
print(y_test.value_counts())

# ============================================================
# 9. TRAIN RANDOM FOREST
# ============================================================

print("\n" + "=" * 70)
print("TRAINING RANDOM FOREST")
print("=" * 70)

rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)

print("\nTraining selesai.")

# ============================================================
# 10. PREDIKSI DATA TESTING
# ============================================================

y_pred = rf.predict(X_test)

# ============================================================
# 11. EVALUASI
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 70)
print("HASIL EVALUASI RANDOM FOREST")
print("=" * 70)

print(f"\nAccuracy : {accuracy:.4f}")
print(f"Accuracy : {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        digits=4,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
labels = sorted(y.unique())

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

print("Labels:")
print(labels)
print()
print(cm)

# ============================================================
# 12. SIMPAN CONFUSION MATRIX
# ============================================================

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

cm_df.to_csv("confusion_matrix_final.csv")

# ============================================================
# 13. FEATURE IMPORTANCE
# ============================================================

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

feature_importance.to_csv(
    "feature_importance_final.csv",
    index=False
)

print("\n10 fitur paling berpengaruh:")

print(
    feature_importance.head(10).to_string(index=False)
)

# ============================================================
# 14. SIMPAN MODEL
# ============================================================

MODEL_FILE = "rf_model_final.pkl"

joblib.dump(
    {
        "model": rf,
        "features": X.columns.tolist(),
        "labels": labels
    },
    MODEL_FILE
)

print("\nModel disimpan sebagai:")
print(MODEL_FILE)

print("\nFile hasil:")
print(" - rf_model_final.pkl")
print(" - confusion_matrix_final.csv")
print(" - feature_importance_final.csv")

print("\n" + "=" * 70)
print("TRAINING RANDOM FOREST SELESAI")
print("=" * 70)
