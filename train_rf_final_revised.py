import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ============================================================
# 1. KONFIGURASI
# ============================================================
DATASET = "dataset_final.csv"
TARGET = "Label"
MODEL_FILE = "rf_model_final.pkl"

TEST_SIZE = 0.20
RANDOM_STATE = 42
N_ESTIMATORS = 300

DROP_COLUMNS = ["Label", "Flow ID", "Src IP", "Dst IP", "Timestamp"]

print("=" * 70)
print("RANDOM FOREST - TRAINING DAN EVALUASI")
print("=" * 70)

# ============================================================
# 2. LOAD DAN VALIDASI DATASET
# ============================================================
df = pd.read_csv(DATASET)

print(f"Jumlah data  : {len(df)}")
print(f"Jumlah kolom : {len(df.columns)}")

if TARGET not in df.columns:
    raise ValueError(f"Kolom target '{TARGET}' tidak ditemukan!")

jumlah_awal = len(df)
df = df.dropna(subset=[TARGET]).copy()
df[TARGET] = df[TARGET].astype(str).str.strip()
df = df[df[TARGET] != ""].copy()

if df.empty:
    raise ValueError("Dataset tidak memiliki baris dengan label yang valid.")

print(f"Data setelah pemeriksaan label: {len(df)}")
if len(df) != jumlah_awal:
    print(f"Baris tanpa label yang dihapus: {jumlah_awal - len(df)}")

print("\nDistribusi label:")
print(df[TARGET].value_counts())

# ============================================================
# 3. PISAHKAN FITUR DAN TARGET
# ============================================================
existing_drop = [col for col in DROP_COLUMNS if col in df.columns]

print("\nKolom yang tidak digunakan sebagai fitur:")
for col in existing_drop:
    print(f" - {col}")

X_raw = df.drop(columns=existing_drop).copy()
y = df[TARGET].copy()

empty_columns = X_raw.columns[X_raw.isna().all()].tolist()
if empty_columns:
    print("\nKolom yang seluruh nilainya kosong akan dihapus:")
    for col in empty_columns:
        print(f" - {col}")
    X_raw = X_raw.drop(columns=empty_columns)

if X_raw.shape[1] == 0:
    raise ValueError("Tidak ada fitur yang tersisa setelah kolom identitas dihapus.")

# ============================================================
# 4. TRAIN / TEST SPLIT SEBELUM PREPROCESSING
# ============================================================
# Preprocessing dipelajari dari data training saja untuk mengurangi
# kebocoran informasi (data leakage) dari data testing.

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\n" + "=" * 70)
print("TRAIN / TEST SPLIT")
print("=" * 70)
print(f"Data training : {len(X_train_raw)}")
print(f"Data testing  : {len(X_test_raw)}")
print("\nDistribusi label training:")
print(y_train.value_counts())
print("\nDistribusi label testing:")
print(y_test.value_counts())

# ============================================================
# 5. PREPROCESSING
# ============================================================
X_train_raw = X_train_raw.replace([np.inf, -np.inf], np.nan)
X_test_raw = X_test_raw.replace([np.inf, -np.inf], np.nan)

categorical_columns = X_train_raw.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

print("\nKolom kategorikal:")
for col in categorical_columns:
    print(f" - {col}")
if not categorical_columns:
    print("Tidak ada kolom kategorikal.")

X_train = pd.get_dummies(
    X_train_raw, columns=categorical_columns, drop_first=False
)
X_test = pd.get_dummies(
    X_test_raw, columns=categorical_columns, drop_first=False
)

# Samakan kolom testing dengan fitur yang dipelajari dari training.
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

X_train = X_train.apply(pd.to_numeric, errors="coerce")
X_test = X_test.apply(pd.to_numeric, errors="coerce")

X_train = X_train.replace([np.inf, -np.inf], np.nan)
X_test = X_test.replace([np.inf, -np.inf], np.nan)

# Median dihitung hanya dari data training.
training_medians = X_train.median(numeric_only=True).fillna(0)
X_train = X_train.fillna(training_medians).fillna(0)
X_test = X_test.fillna(training_medians).fillna(0)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

non_numeric = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
if non_numeric:
    raise ValueError(f"Fitur non-numerik masih ditemukan: {non_numeric}")

print(f"\nJumlah fitur setelah preprocessing: {X_train.shape[1]}")

# ============================================================
# 6. TRAIN RANDOM FOREST
# ============================================================
print("\n" + "=" * 70)
print("TRAINING RANDOM FOREST")
print("=" * 70)

rf = RandomForestClassifier(
    n_estimators=N_ESTIMATORS,
    random_state=RANDOM_STATE,
    n_jobs=-1
)
rf.fit(X_train, y_train)
print("Training selesai.")

# ============================================================
# 7. PREDIKSI DAN EVALUASI DATA TESTING
# ============================================================
y_pred = rf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
labels = sorted(y.unique())

print("\n" + "=" * 70)
print("HASIL EVALUASI RANDOM FOREST")
print("=" * 70)
print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred, labels=labels, digits=4, zero_division=0
))

cm = confusion_matrix(y_test, y_pred, labels=labels)
print("\nUrutan label confusion matrix:")
print(labels)
print("\nConfusion Matrix:")
print(cm)

cm_df = pd.DataFrame(cm, index=labels, columns=labels)
cm_df.index.name = "Actual"
cm_df.columns.name = "Predicted"
cm_df.to_csv("confusion_matrix_final.csv")

test_results = pd.DataFrame({
    "Actual_Label": y_test.to_numpy(),
    "RF_Prediction": y_pred
}, index=y_test.index)
test_results.to_csv("rf_test_predictions_final.csv", index_label="Original_Row_Index")

# ============================================================
# 8. FEATURE IMPORTANCE
# ============================================================
feature_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": rf.feature_importances_
}).sort_values(by="Importance", ascending=False)

feature_importance.to_csv("feature_importance_final.csv", index=False)

print("\n10 fitur paling berpengaruh:")
print(feature_importance.head(10).to_string(index=False))

# ============================================================
# 9. SIMPAN MODEL DAN PREPROCESSING
# ============================================================
# Script prediksi berikutnya perlu menggunakan 'medians' ini,
# bukan menghitung median baru dari data prediksi.

model_bundle = {
    "model": rf,
    "features": X_train.columns.tolist(),
    "labels": labels,
    "medians": training_medians.to_dict(),
    "categorical_columns": categorical_columns,
    "drop_columns": existing_drop,
    "target": TARGET,
    "test_size": TEST_SIZE,
    "random_state": RANDOM_STATE
}
joblib.dump(model_bundle, MODEL_FILE)

print("\nModel disimpan sebagai:", MODEL_FILE)
print("File hasil:")
print(" - rf_model_final.pkl")
print(" - confusion_matrix_final.csv")
print(" - rf_test_predictions_final.csv")
print(" - feature_importance_final.csv")

print("\nCATATAN METODOLOGIS:")
print(
    "Evaluasi ini menggunakan pembagian acak berstrata 80:20. "
    "Jika beberapa baris berasal dari PCAP/sesi serangan yang sama, "
    "baris terkait dapat masuk ke training dan testing sekaligus. "
    "Evaluasi yang lebih kuat sebaiknya membagi data berdasarkan "
    "kelompok PCAP atau sesi eksperimen."
)

print("\n" + "=" * 70)
print("TRAINING RANDOM FOREST SELESAI")
print("=" * 70)
