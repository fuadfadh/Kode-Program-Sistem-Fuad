
import pandas as pd
import numpy as np

# ==========================================
# KONFIGURASI FILE
# ==========================================

DATASET_FILE = "dataset_final_revised.csv"
HYBRID_FILE = "hybrid_sessions_union_revised.csv"

OUTPUT_GT = "ground_truth_session_experiment_revised.csv"
OUTPUT_HYBRID = "hybrid_sessions_ground_truth_revised.csv"
OUTPUT_AUDIT = "audit_ground_truth_hybrid_revised.csv"


# ==========================================
# FUNGSI NORMALISASI
# ==========================================

def normalize(value):
    if pd.isna(value):
        return ""

    value = str(value).strip()

    if value.endswith(".0"):
        try:
            number = float(value)
            if number.is_integer():
                return str(int(number))
        except ValueError:
            pass

    return value


def normalize_protocol(value):
    value = normalize(value).upper()

    mapping = {
        "TCP": "6",
        "UDP": "17",
        "ICMP": "1",
        "ICMPV6": "58"
    }

    return mapping.get(value, value)


def create_flow_key(row):
    endpoint_a = (
        normalize(row["Src IP"]),
        normalize(row["Src Port"])
    )

    endpoint_b = (
        normalize(row["Dst IP"]),
        normalize(row["Dst Port"])
    )

    endpoint_a, endpoint_b = sorted(
        [endpoint_a, endpoint_b]
    )

    protocol = normalize_protocol(row["Protocol"])

    return (
        f"{endpoint_a[0]}|{endpoint_a[1]}|"
        f"{endpoint_b[0]}|{endpoint_b[1]}|{protocol}"
    )


# ==========================================
# 1. MEMBACA DATASET
# ==========================================

dataset = pd.read_csv(DATASET_FILE, low_memory=False)

required_columns = [
    "Experiment_ID",
    "Src IP",
    "Src Port",
    "Dst IP",
    "Dst Port",
    "Protocol",
    "Label"
]

for column in required_columns:
    if column not in dataset.columns:
        raise ValueError(
            f"Kolom {column} tidak ditemukan pada dataset."
        )

dataset["Experiment_ID"] = (
    dataset["Experiment_ID"].map(normalize)
)

dataset["Flow_Key"] = dataset.apply(
    create_flow_key,
    axis=1
)


# ==========================================
# 2. MEMBENTUK GROUND TRUTH
# ==========================================

def determine_label(labels):
    unique_labels = sorted(
        set(str(label) for label in labels)
    )

    if unique_labels == ["Normal"]:
        return "Normal"

    if len(unique_labels) == 1:
        return unique_labels[0]

    return "Attack"


ground_truth = (
    dataset.groupby(
        ["Experiment_ID", "Flow_Key"],
        dropna=False
    )
    .agg(
        Flow_Count=("Label", "size"),
        Label_Count=("Label", "nunique"),
        Original_Labels=(
            "Label",
            lambda x: " | ".join(
                sorted(set(str(v) for v in x))
            )
        ),
        Ground_Truth_Label=(
            "Label",
            determine_label
        )
    )
    .reset_index()
)

ground_truth["Ground_Truth_Binary"] = np.where(
    ground_truth["Ground_Truth_Label"] == "Normal",
    "Normal",
    "Attack"
)

ground_truth.to_csv(
    OUTPUT_GT,
    index=False
)


# ==========================================
# 3. MEMBACA DATA HYBRID
# ==========================================

hybrid = pd.read_csv(
    HYBRID_FILE,
    low_memory=False
)

required_hybrid = [
    "Experiment_ID",
    "Flow_Key",
    "RF_Prediction"
]

for column in required_hybrid:
    if column not in hybrid.columns:
        raise ValueError(
            f"Kolom {column} tidak ditemukan pada data Hybrid."
        )

hybrid["Experiment_ID"] = (
    hybrid["Experiment_ID"].map(normalize)
)

hybrid["Flow_Key"] = hybrid["Flow_Key"].map(normalize)


# ==========================================
# 4. PENCOCOKAN GROUND TRUTH
# ==========================================

ground_truth["Experiment_ID"] = (
    ground_truth["Experiment_ID"].map(normalize)
)

ground_truth["Flow_Key"] = (
    ground_truth["Flow_Key"].map(normalize)
)

result = hybrid.merge(
    ground_truth,
    on=["Experiment_ID", "Flow_Key"],
    how="left",
    validate="many_to_one",
    indicator=True,
    suffixes=("", "_GT")
)

result["Ground_Truth_Match"] = (
    result["_merge"] == "both"
)

result.drop(
    columns=["_merge"],
    inplace=True
)


# ==========================================
# 5. PREDIKSI BINARY RANDOM FOREST
# ==========================================

result["RF_Binary_Prediction"] = np.where(
    result["RF_Prediction"].astype(str) == "Normal",
    "Normal",
    "Attack"
)


# ==========================================
# 6. STATUS ALERT SNORT
# ==========================================

if "Snort_Match" in result.columns:

    snort_alert = (
        result["Snort_Match"]
        .fillna(False)
        .astype(str)
        .str.lower()
        .isin(["true", "1", "yes"])
    )

else:
    snort_alert = pd.Series(
        False,
        index=result.index
    )


result["Snort_Binary_Prediction"] = np.where(
    snort_alert,
    "Attack",
    "No_Alert"
)


# ==========================================
# 7. PREDIKSI HYBRID BINARY
# ==========================================

result["Hybrid_Binary_Prediction"] = np.where(
    (
        snort_alert
        | (result["RF_Binary_Prediction"] == "Attack")
    ),
    "Attack",
    "Normal"
)


# ==========================================
# 8. MENYIMPAN DATA HYBRID + GROUND TRUTH
# ==========================================

result.to_csv(
    OUTPUT_HYBRID,
    index=False
)


# ==========================================
# 9. MEMBUAT AUDIT
# ==========================================

matched = int(
    result["Ground_Truth_Match"].sum()
)

unmatched = int(
    (~result["Ground_Truth_Match"]).sum()
)

audit = pd.DataFrame([
    {
        "Item": "Dataset Rows",
        "Value": len(dataset),
        "Note": "Jumlah baris dataset sumber."
    },
    {
        "Item": "Ground Truth Sessions",
        "Value": len(ground_truth),
        "Note": "Dikelompokkan berdasarkan Experiment_ID dan Flow_Key."
    },
    {
        "Item": "Hybrid Union Rows",
        "Value": len(hybrid),
        "Note": "Jumlah baris data Hybrid."
    },
    {
        "Item": "Ground Truth Matched",
        "Value": matched,
        "Note": "Berhasil dicocokkan berdasarkan dua kunci."
    },
    {
        "Item": "Ground Truth Unmatched",
        "Value": unmatched,
        "Note": "Belum menemukan pasangan Ground Truth."
    },
    {
        "Item": "Snort Alert Rows",
        "Value": int(snort_alert.sum()),
        "Note": "Baris dengan pasangan alert Snort."
    },
    {
        "Item": "No Snort Alert Rows",
        "Value": int((~snort_alert).sum()),
        "Note": "Tidak otomatis berarti Normal."
    }
])

audit.to_csv(
    OUTPUT_AUDIT,
    index=False
)


# ==========================================
# 10. MENAMPILKAN HASIL
# ==========================================

print("\nPROSES SELESAI")

print("Ground Truth:", OUTPUT_GT)
print("Hybrid + Ground Truth:", OUTPUT_HYBRID)
print("Audit:", OUTPUT_AUDIT)

print("\nRINGKASAN")

print("Jumlah dataset:", len(dataset))
print("Jumlah Ground Truth:", len(ground_truth))
print("Jumlah Hybrid:", len(hybrid))
print("Ground Truth cocok:", matched)
print("Ground Truth tidak cocok:", unmatched)

print("\nDISTRIBUSI GROUND TRUTH")

print(
    ground_truth["Ground_Truth_Label"]
    .value_counts()
)

print("\nDISTRIBUSI EKSPERIMEN")

print(
    ground_truth.groupby("Experiment_ID").size()
)
