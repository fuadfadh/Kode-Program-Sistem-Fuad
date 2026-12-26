import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ============================================================
# 1. KONFIGURASI
# ============================================================
DATASET = "dataset_final_revised.csv"
TARGET = "Label"
MODEL_FILE = "rf_model_final.pkl"
TEST_SIZE = 0.20
N_SPLITS = 5
RANDOM_STATE = 42
N_ESTIMATORS = 300

# Metadata dan identitas jaringan tidak boleh menjadi fitur prediksi.
IDENTITY_COLUMNS = [
    "PCAP_Name", "Experiment_ID", "Flow ID", "Src IP", "Src Port",
    "Dst IP", "Dst Port", "Timestamp"
]
REQUIRED_GROUP_COLUMNS = ["Experiment_ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol"]

print("=" * 72)
print("RANDOM FOREST - GROUP-AWARE TRAINING DAN EVALUASI")
print("=" * 72)

# ============================================================
# 2. LOAD DAN VALIDASI
# ============================================================
df = pd.read_csv(DATASET)
print(f"Jumlah data  : {len(df)}")
print(f"Jumlah kolom : {len(df.columns)}")

for col in [TARGET] + REQUIRED_GROUP_COLUMNS:
    if col not in df.columns:
        raise ValueError(f"Kolom wajib '{col}' tidak ditemukan dalam dataset.")

before = len(df)
df = df.dropna(subset=[TARGET]).copy()
df[TARGET] = df[TARGET].astype(str).str.strip()
df = df[df[TARGET] != ""].copy()
print(f"Baris label valid: {len(df)} (dihapus: {before-len(df)})")

if df[TARGET].nunique() < 2:
    raise ValueError("Diperlukan minimal dua kelas label untuk pelatihan.")

print("\nDistribusi label:")
print(df[TARGET].value_counts().to_string())
print("\nDistribusi PCAP:")
print(df.groupby(["PCAP_Name", TARGET], dropna=False).size().to_string())

# ============================================================
# 3. BENTUK KELOMPOK FLOW
# ============================================================
# Endpoint diurutkan agar arah komunikasi tidak membuat dua group berbeda.
# Grouping ini mencegah flow dengan pasangan endpoint/protokol yang sama
# tersebar ke train dan test. Ini bukan sessionization berbasis timeout.
def make_endpoint(ip, port):
    return f"{str(ip).strip()}:{str(port).strip()}"

src = df.apply(lambda r: make_endpoint(r["Src IP"], r["Src Port"]), axis=1)
dst = df.apply(lambda r: make_endpoint(r["Dst IP"], r["Dst Port"]), axis=1)
endpoints = ["|".join(sorted((a, b))) for a, b in zip(src, dst)]
protocol = df["Protocol"].astype(str).str.strip()
experiment = df["Experiment_ID"].astype(str).str.strip()
groups = experiment + "||" + pd.Series(endpoints, index=df.index) + "||" + protocol

# ============================================================
# 4. PILIH FOLD STRATIFIED GROUP
# ============================================================
# Uji beberapa fold, pilih fold dengan proporsi test paling dekat 20%,
# dengan syarat seluruh kelas muncul di train dan test.
X_raw = df.drop(columns=[c for c in [TARGET] + IDENTITY_COLUMNS if c in df.columns]).copy()
y = df[TARGET].copy()

X_raw = X_raw.replace([np.inf, -np.inf], np.nan)
all_empty = X_raw.columns[X_raw.isna().all()].tolist()
if all_empty:
    X_raw = X_raw.drop(columns=all_empty)
if X_raw.shape[1] == 0:
    raise ValueError("Tidak ada fitur yang tersisa untuk pelatihan.")

splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
all_labels = set(y.unique())
candidates = []
for fold_no, (train_idx, test_idx) in enumerate(splitter.split(X_raw, y, groups), start=1):
    train_labels = set(y.iloc[train_idx].unique())
    test_labels = set(y.iloc[test_idx].unique())
    if train_labels == all_labels and test_labels == all_labels:
        test_fraction = len(test_idx) / len(df)
        # Penalti utama: jarak dari target test_size; penalti kecil: selisih proporsi kelas.
        full_dist = y.value_counts(normalize=True)
        test_dist = y.iloc[test_idx].value_counts(normalize=True)
        dist_error = sum(abs(full_dist.get(k, 0) - test_dist.get(k, 0)) for k in all_labels)
        score = abs(test_fraction - TEST_SIZE) + 0.10 * dist_error
        candidates.append((score, fold_no, train_idx, test_idx))

if not candidates:
    raise ValueError(
        "Tidak ditemukan fold yang memuat seluruh kelas di train dan test. "
        "Periksa jumlah group per kelas; jangan kembali ke split acak tanpa menjelaskan keterbatasannya."
    )

_, selected_fold, train_idx, test_idx = min(candidates, key=lambda x: x[0])
X_train_raw, X_test_raw = X_raw.iloc[train_idx].copy(), X_raw.iloc[test_idx].copy()
y_train, y_test = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()

print("\n" + "=" * 72)
print("HASIL PEMBAGIAN DATA BERBASIS GROUP FLOW")
print("=" * 72)
print(f"Fold terpilih : {selected_fold} dari {N_SPLITS}")
print(f"Training      : {len(train_idx)} ({len(train_idx)/len(df)*100:.2f}%)")
print(f"Testing       : {len(test_idx)} ({len(test_idx)/len(df)*100:.2f}%)")
print("Label training:\n", y_train.value_counts().to_string())
print("Label testing:\n", y_test.value_counts().to_string())

# ============================================================
# 5. PREPROCESSING - FIT PADA TRAINING SAJA
# ============================================================
categorical = X_train_raw.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
X_train = pd.get_dummies(X_train_raw, columns=categorical, drop_first=False)
X_test = pd.get_dummies(X_test_raw, columns=categorical, drop_first=False)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

X_train = X_train.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
X_test = X_test.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
medians = X_train.median(numeric_only=True).fillna(0)
X_train = X_train.fillna(medians).fillna(0)
X_test = X_test.fillna(medians).fillna(0)

if X_train.select_dtypes(exclude=[np.number]).shape[1] > 0:
    raise ValueError("Masih terdapat fitur non-numerik setelah preprocessing.")

# ============================================================
# 6. TRAIN RANDOM FOREST
# ============================================================
rf = RandomForestClassifier(
    n_estimators=N_ESTIMATORS,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    class_weight="balanced_subsample"
)
rf.fit(X_train, y_train)

# ============================================================
# 7. EVALUASI TESTING
# ============================================================
y_pred = rf.predict(X_test)
labels = sorted(y.unique())
accuracy = accuracy_score(y_test, y_pred)
print("\n" + "=" * 72)
print("HASIL EVALUASI RANDOM FOREST")
print("=" * 72)
print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
print(classification_report(y_test, y_pred, labels=labels, digits=4, zero_division=0))
cm = confusion_matrix(y_test, y_pred, labels=labels)
cm_df = pd.DataFrame(cm, index=labels, columns=labels)
cm_df.index.name = "Actual"
cm_df.columns.name = "Predicted"
cm_df.to_csv("confusion_matrix_final.csv")
print("Confusion matrix:\n", cm_df.to_string())

# Sertakan metadata sumber dan fitur asli untuk audit serta pembentukan sesi.
test_results = df.iloc[test_idx].copy()
test_results["Actual_Label"] = y_test.to_numpy()
test_results["RF_Prediction"] = y_pred
if hasattr(rf, "predict_proba"):
    test_results["RF_Max_Probability"] = rf.predict_proba(X_test).max(axis=1)
test_results.to_csv("rf_test_predictions_final.csv", index_label="Original_Row_Index")

# ============================================================
# 8. FEATURE IMPORTANCE
# ============================================================
importance = pd.DataFrame({"Feature": X_train.columns, "Importance": rf.feature_importances_})
importance = importance.sort_values("Importance", ascending=False)
importance.to_csv("feature_importance_final.csv", index=False)
print("\n10 fitur teratas:\n", importance.head(10).to_string(index=False))

# ============================================================
# 9. SIMPAN MODEL + PREPROCESSING
# ============================================================
model_bundle = {
    "model": rf,
    "features": X_train.columns.tolist(),
    "labels": labels,
    "medians": medians.to_dict(),
    "categorical_columns": categorical,
    "drop_columns": [c for c in [TARGET] + IDENTITY_COLUMNS if c in df.columns],
    "target": TARGET,
    "test_size_target": TEST_SIZE,
    "selected_fold": selected_fold,
    "n_splits": N_SPLITS,
    "grouping": "Experiment_ID + canonical endpoint pair + Protocol",
    "random_state": RANDOM_STATE
}
joblib.dump(model_bundle, MODEL_FILE)

print("\nFile hasil:")
for f in [MODEL_FILE, "confusion_matrix_final.csv", "rf_test_predictions_final.csv", "feature_importance_final.csv"]:
    print(" -", f)
print("\nCATATAN METODOLOGIS:")
print(
    "Pembagian dilakukan dengan StratifiedGroupKFold berdasarkan Experiment_ID, "
    "pasangan endpoint dua arah, dan Protocol. Baris dalam group yang sama tidak "
    "dibagi ke train dan test. Namun, karena setiap PCAP mewakili kelas/skenario "
    "tertentu, evaluasi ini belum membuktikan generalisasi pada PCAP baru atau "
    "serangan baru. Group ini juga bukan sesi waktu; sessionization harus dilakukan "
    "terpisah dengan aturan timeout yang tervalidasi."
)
print("\nTRAINING RANDOM FOREST SELESAI")
