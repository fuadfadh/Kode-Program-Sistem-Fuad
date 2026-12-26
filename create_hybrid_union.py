import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

RF_FILE = "rf_sessions_hybrid.csv"
SNORT_FILE = "snort_sessions_hybrid.csv"
OUTPUT_FILE = "hybrid_sessions_union.csv"


# ============================================================
# FUNCTION: NORMALIZE VALUE
# ============================================================

def norm(value):
    """
    Normalisasi nilai agar konsisten.
    """
    if pd.isna(value):
        return ""

    return str(value).strip()


# ============================================================
# FUNCTION: CREATE CANONICAL HYBRID KEY
# ============================================================

def make_hybrid_key(row, src_ip, src_port, dst_ip, dst_port, protocol):

    s_ip = norm(row[src_ip])
    s_port = norm(row[src_port])

    d_ip = norm(row[dst_ip])
    d_port = norm(row[dst_port])

    proto = norm(row[protocol])

    endpoint1 = (s_ip, s_port)
    endpoint2 = (d_ip, d_port)

    # Urutkan endpoint agar arah komunikasi tidak memengaruhi key
    endpoints = sorted([endpoint1, endpoint2])

    return (
        f"{endpoints[0][0]}|{endpoints[0][1]}|"
        f"{endpoints[1][0]}|{endpoints[1][1]}|"
        f"{proto}"
    )


# ============================================================
# START
# ============================================================

print("=" * 60)
print("CREATE HYBRID UNION - CANONICAL KEY")
print("=" * 60)

print("\nFile RF    :", RF_FILE)
print("File Snort :", SNORT_FILE)


# ============================================================
# LOAD DATA
# ============================================================

rf = pd.read_csv(RF_FILE)
snort = pd.read_csv(SNORT_FILE)

print("\nJumlah data awal:")
print("RF    :", len(rf))
print("Snort :", len(snort))


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

rf_required = [
    "Src IP",
    "Src Port",
    "Dst IP",
    "Dst Port",
    "Protocol",
    "RF_Prediction"
]

snort_required = [
    "Src IP",
    "Src Port",
    "Dst IP",
    "Dst Port",
    "Protocol",
    "Snort_Label"
]

for col in rf_required:
    if col not in rf.columns:
        raise ValueError(
            f"Kolom '{col}' tidak ditemukan pada {RF_FILE}"
        )

for col in snort_required:
    if col not in snort.columns:
        raise ValueError(
            f"Kolom '{col}' tidak ditemukan pada {SNORT_FILE}"
        )


# ============================================================
# CREATE CANONICAL HYBRID KEY
# ============================================================

print("\nMembuat Hybrid_Key RF...")

rf["Hybrid_Key"] = rf.apply(
    lambda row: make_hybrid_key(
        row,
        "Src IP",
        "Src Port",
        "Dst IP",
        "Dst Port",
        "Protocol"
    ),
    axis=1
)


print("Membuat Hybrid_Key Snort...")

snort["Hybrid_Key"] = snort.apply(
    lambda row: make_hybrid_key(
        row,
        "Src IP",
        "Src Port",
        "Dst IP",
        "Dst Port",
        "Protocol"
    ),
    axis=1
)


# ============================================================
# CHECK RF NORMAL BEFORE DEDUPLICATION
# ============================================================

print("\n" + "=" * 60)
print("PEMERIKSAAN RF")
print("=" * 60)

rf_normal = rf[
    rf["RF_Prediction"].astype(str).str.strip() == "Normal"
].copy()

print("\nRF Normal flow :", len(rf_normal))
print("RF Normal key unik :", rf_normal["Hybrid_Key"].nunique())


# ============================================================
# CHECK DUPLICATE KEY
# ============================================================

rf_duplicate_count = rf["Hybrid_Key"].duplicated().sum()
snort_duplicate_count = snort["Hybrid_Key"].duplicated().sum()

print("\nDuplicate Hybrid_Key sebelum deduplikasi:")
print("RF    :", rf_duplicate_count)
print("Snort :", snort_duplicate_count)


# ============================================================
# DEDUPLICATION
# ============================================================

rf = rf.drop_duplicates(
    subset=["Hybrid_Key"],
    keep="first"
).copy()

snort = snort.drop_duplicates(
    subset=["Hybrid_Key"],
    keep="first"
).copy()

print("\nSetelah deduplikasi:")
print("RF session unik    :", len(rf))
print("Snort session unik :", len(snort))


# ============================================================
# RENAME RF COLUMNS
# ============================================================

rf = rf.rename(columns={
    "Session_ID": "Session_ID_RF",
    "Session_Key": "Session_Key_RF",
    "Src IP": "Src_IP_RF",
    "Src Port": "Src_Port_RF",
    "Dst IP": "Dst_IP_RF",
    "Dst Port": "Dst_Port_RF",
    "Protocol": "Protocol_RF",
    "Timestamp": "Timestamp_RF",
    "Label": "Label_RF"
})


# ============================================================
# RENAME SNORT COLUMNS
# ============================================================

snort = snort.rename(columns={
    "Session_ID": "Session_ID_Snort",
    "Session_Key": "Session_Key_Snort",
    "Src IP": "Src_IP_Snort",
    "Src Port": "Src_Port_Snort",
    "Dst IP": "Dst_IP_Snort",
    "Dst Port": "Dst_Port_Snort",
    "Protocol": "Protocol_Snort",
    "Timestamp": "Timestamp_Snort",
    "classification": "Classification"
})


# ============================================================
# OUTER MERGE
# ============================================================

print("\nMelakukan merge RF + Snort...")

hybrid = pd.merge(
    rf,
    snort,
    on="Hybrid_Key",
    how="outer",
    indicator=True
)


# ============================================================
# MATCH STATUS
# ============================================================

hybrid["Match_Status"] = hybrid["_merge"].map({
    "both": "RF+Snort",
    "left_only": "RF-only",
    "right_only": "Snort-only"
})


# Hapus kolom teknis merge
hybrid.drop(
    columns=["_merge"],
    inplace=True
)


# ============================================================
# SORT
# ============================================================

hybrid = hybrid.sort_values(
    by=["Match_Status", "Hybrid_Key"]
).reset_index(drop=True)


# ============================================================
# SAVE
# ============================================================

hybrid.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# STATISTICS
# ============================================================

print("\n" + "=" * 60)
print("HASIL HYBRID UNION")
print("=" * 60)

print("\nTotal session :", len(hybrid))

print("\nDistribusi Match_Status:")
print(
    hybrid["Match_Status"]
    .value_counts()
    .to_string()
)

print("\nHybrid_Key unik:")
print(
    hybrid["Hybrid_Key"].nunique()
)

print("\nDuplicate Hybrid_Key:")
print(
    hybrid["Hybrid_Key"].duplicated().sum()
)


# ============================================================
# RF PREDICTION
# ============================================================

print("\nDistribusi RF Prediction:")
print(
    hybrid["RF_Prediction"]
    .value_counts(dropna=False)
    .to_string()
)


# ============================================================
# SNORT LABEL
# ============================================================

print("\nDistribusi Snort Label:")
print(
    hybrid["Snort_Label"]
    .value_counts(dropna=False)
    .to_string()
)


# ============================================================
# IMPORTANT: CHECK NORMAL AFTER MERGE
# ============================================================

print("\n" + "=" * 60)
print("CEK RF NORMAL SETELAH MERGE")
print("=" * 60)

hybrid_rf_normal = hybrid[
    hybrid["RF_Prediction"].astype(str).str.strip() == "Normal"
].copy()

print(
    "\nRF Normal di Hybrid Union :",
    len(hybrid_rf_normal)
)

print(
    "RF Normal Hybrid_Key unik :",
    hybrid_rf_normal["Hybrid_Key"].nunique()
)

print("\nDistribusi Match_Status RF Normal:")

print(
    hybrid_rf_normal["Match_Status"]
    .value_counts(dropna=False)
    .to_string()
)


# ============================================================
# CHECK NORMAL KEY
# ============================================================

print("\n" + "=" * 60)
print("CONTOH RF NORMAL")
print("=" * 60)

if len(hybrid_rf_normal) > 0:

    print(
        hybrid_rf_normal[
            [
                "Hybrid_Key",
                "RF_Prediction",
                "RF_Confidence",
                "Snort_Label",
                "Match_Status"
            ]
        ]
        .head(20)
        .to_string(index=False)
    )

else:
    print("TIDAK ADA RF NORMAL")


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 60)
print("PROSES SELESAI")
print("=" * 60)

print("\nFile berhasil dibuat:")
print(OUTPUT_FILE)
