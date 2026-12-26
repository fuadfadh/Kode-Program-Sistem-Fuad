import pandas as pd
import numpy as np
import joblib

# ============================================================
# RF PREDICTION - DATASET FINAL
# ============================================================

DATASET = "dataset_final.csv"
MODEL_FILE = "rf_model_final.pkl"
OUTPUT_FILE = "rf_predictions_final.csv"

print("=" * 70)
print("RANDOM FOREST - PREDIKSI DATASET FINAL")
print("=" * 70)

# ============================================================
# 1. LOAD DATASET
# ============================================================

df = pd.read_csv(DATASET)

print(f"\nJumlah data : {len(df)}")

# ============================================================
# 2. LOAD MODEL
# ============================================================

model_data = joblib.load(MODEL_FILE)

rf = model_data["model"]
trained_features = model_data["features"]
labels = model_data["labels"]

print("Model berhasil dimuat.")
print(f"Jumlah fitur model : {len(trained_features)}")
print(f"Label model        : {labels}")

# ============================================================
# 3. SIAPKAN FITUR
# ============================================================

DROP_COLUMNS = [
    "Label",
    "Flow ID",
    "Src IP",
    "Dst IP",
    "Timestamp"
]

existing_drop = [
    col for col in DROP_COLUMNS
    if col in df.columns
]

X = df.drop(columns=existing_drop)

# ============================================================
# 4. ENCODING
# ============================================================

categorical_columns = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

if categorical_columns:

    X = pd.get_dummies(
        X,
        columns=categorical_columns,
        drop_first=False
    )

# ============================================================
# 5. SAMAKAN FITUR DENGAN MODEL
# ============================================================

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

X = X.fillna(0)

# Memastikan urutan dan jumlah fitur
# sama persis dengan saat training.

X = X.reindex(
    columns=trained_features,
    fill_value=0
)

print(f"\nJumlah fitur setelah preprocessing : {len(X.columns)}")

# ============================================================
# 6. PREDIKSI
# ============================================================

print("\nMelakukan prediksi...")

predictions = rf.predict(X)

# ============================================================
# 7. CONFIDENCE / PROBABILITAS
# ============================================================

probabilities = rf.predict_proba(X)

confidence = probabilities.max(axis=1)

# ============================================================
# 8. BUAT HASIL PREDIKSI
# ============================================================

result = df.copy()

result["RF_Prediction"] = predictions
result["RF_Confidence"] = confidence

# ============================================================
# 9. SIMPAN HASIL
# ============================================================

result.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nPrediksi selesai.")

print("\nDistribusi hasil prediksi:")
print(
    result["RF_Prediction"]
    .value_counts()
)

print("\nConfidence rata-rata:")
print(
    f"{result['RF_Confidence'].mean() * 100:.2f}%"
)

print(f"\nFile disimpan sebagai:")
print(OUTPUT_FILE)

print("\n" + "=" * 70)
print("RF PREDICTION SELESAI")
print("=" * 70)
