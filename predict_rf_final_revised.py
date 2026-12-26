import pandas as pd
import numpy as np
import joblib

# ============================================================
# RANDOM FOREST - PREDIKSI DATASET FINAL
# Kompatibel dengan train_rf_final_revised.py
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

print(f"Jumlah data: {len(df)}")

if df.empty:
    raise ValueError("Dataset kosong. Tidak ada data yang dapat diprediksi.")

# ============================================================
# 2. LOAD MODEL DAN INFORMASI PREPROCESSING
# ============================================================

model_data = joblib.load(MODEL_FILE)

required_keys = ["model", "features", "labels", "medians", "categorical_columns"]
missing_keys = [key for key in required_keys if key not in model_data]

if missing_keys:
    raise ValueError(
        "Format model belum sesuai dengan train_rf_final_revised.py. "
        f"Informasi yang tidak ditemukan: {missing_keys}. "
        "Jalankan training ulang menggunakan script revisi terlebih dahulu."
    )

rf = model_data["model"]
trained_features = model_data["features"]
labels = model_data["labels"]
training_medians = pd.Series(model_data["medians"])
categorical_columns = model_data["categorical_columns"]

print("\nModel berhasil dimuat.")
print(f"Jumlah fitur model: {len(trained_features)}")
print(f"Label model: {labels}")

# ============================================================
# 3. SIAPKAN FITUR
# ============================================================

# Kolom target dan identitas tidak digunakan sebagai fitur.
drop_columns = model_data.get(
    "drop_columns",
    ["Label", "Flow ID", "Src IP", "Dst IP", "Timestamp"]
)

existing_drop = [col for col in drop_columns if col in df.columns]
X = df.drop(columns=existing_drop).copy()

# ============================================================
# 4. PREPROCESSING MENGIKUTI DATA TRAINING
# ============================================================

# Bersihkan nilai tak hingga.
X = X.replace([np.inf, -np.inf], np.nan)

# Gunakan daftar kolom kategorikal dari model training.
# Hanya kolom yang benar-benar tersedia pada dataset prediksi
# yang dimasukkan ke proses one-hot encoding.
available_categorical = [
    col for col in categorical_columns if col in X.columns
]

if available_categorical:
    X = pd.get_dummies(
        X,
        columns=available_categorical,
        drop_first=False
    )

# Pastikan seluruh fitur numerik.
X = X.apply(pd.to_numeric, errors="coerce")

# ============================================================
# 5. SAMAKAN FITUR DAN ISI NILAI KOSONG
# ============================================================

# Samakan nama, jumlah, dan urutan fitur dengan model.
# Fitur yang tidak ada di dataset prediksi diisi 0.
X = X.reindex(columns=trained_features, fill_value=0)

# Median berasal dari data training, bukan dihitung ulang
# dari dataset yang sedang diprediksi.
training_medians = training_medians.reindex(
    columns=trained_features
).fillna(0)

X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(training_medians).fillna(0)

if X.isna().sum().sum() > 0:
    raise ValueError("Masih terdapat nilai kosong setelah preprocessing.")

if X.shape[1] != len(trained_features):
    raise ValueError("Jumlah fitur tidak sesuai dengan fitur model.")

print(f"\nJumlah fitur setelah preprocessing: {X.shape[1]}")

# ============================================================
# 6. PREDIKSI
# ============================================================

print("\nMelakukan prediksi Random Forest...")
predictions = rf.predict(X)

# ============================================================
# 7. PROBABILITAS PREDIKSI
# ============================================================

probabilities = rf.predict_proba(X)
predicted_probability = probabilities.max(axis=1)

# Nilai ini adalah probabilitas maksimum kelas hasil prediksi,
# bukan jaminan tingkat kepastian atau probabilitas terkalibrasi.

# ============================================================
# 8. SUSUN HASIL
# ============================================================

result = df.copy()
result["RF_Prediction"] = predictions
result["RF_Confidence"] = predicted_probability

# ============================================================
# 9. SIMPAN HASIL
# ============================================================

result.to_csv(OUTPUT_FILE, index=False)

print("\nPrediksi selesai.")
print("\nDistribusi hasil prediksi:")
print(result["RF_Prediction"].value_counts())

print("\nRata-rata probabilitas maksimum prediksi:")
print(f"{result['RF_Confidence'].mean() * 100:.2f}%")

print(f"\nFile disimpan sebagai: {OUTPUT_FILE}")

print("\n" + "=" * 70)
print("RF PREDICTION SELESAI")
print("=" * 70)

print(
    "\nCATATAN PENTING:\n"
    "Script ini memprediksi seluruh baris dalam dataset_final.csv. "
    "Hasilnya dapat digunakan untuk proses penggabungan data/pipeline, "
    "tetapi jangan langsung digunakan sebagai hasil evaluasi performa "
    "model karena dataset ini juga memuat data yang digunakan saat training. "
    "Untuk evaluasi independen 20% data testing, gunakan file "
    "rf_test_predictions_final.csv yang dihasilkan oleh script training."
)
