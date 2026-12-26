import pandas as pd
import hashlib

INPUT_FILE = "rf_predictions_final.csv"
OUTPUT_FILE = "rf_sessions_final.csv"

print("=" * 70)
print("PEMBENTUKAN RF SESSION FINAL")
print("=" * 70)

# ============================================================
# 1. LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)

print(f"\nJumlah flow : {len(df)}")

# ============================================================
# 2. CEK KOLOM
# ============================================================

required_columns = [
    "Src IP",
    "Src Port",
    "Dst IP",
    "Dst Port",
    "Protocol",
    "Timestamp",
    "RF_Prediction",
    "RF_Confidence"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Kolom tidak ditemukan: {missing}"
    )

# ============================================================
# 3. NORMALISASI
# ============================================================

df["Src IP"] = df["Src IP"].astype(str)
df["Dst IP"] = df["Dst IP"].astype(str)

df["Src Port"] = df["Src Port"].astype(str)
df["Dst Port"] = df["Dst Port"].astype(str)

df["Protocol"] = df["Protocol"].astype(str)

# ============================================================
# 4. PARSING TIMESTAMP
# ============================================================

df["Timestamp"] = pd.to_datetime(
    df["Timestamp"],
    format="mixed",
    errors="coerce"
)

if df["Timestamp"].isna().sum() > 0:
    print(
        "\nPERINGATAN:",
        df["Timestamp"].isna().sum(),
        "Timestamp tidak dapat diproses."
    )

# ============================================================
# 5. BIDIRECTIONAL SESSION KEY
# ============================================================

def create_bidirectional_session(row):

    endpoint_1 = (
        str(row["Src IP"]),
        str(row["Src Port"])
    )

    endpoint_2 = (
        str(row["Dst IP"]),
        str(row["Dst Port"])
    )

    # Urutkan endpoint agar arah komunikasi tidak berpengaruh
    endpoints = sorted([
        endpoint_1,
        endpoint_2
    ])

    protocol = str(row["Protocol"])

    key = (
        f"{endpoints[0][0]}|"
        f"{endpoints[0][1]}|"
        f"{endpoints[1][0]}|"
        f"{endpoints[1][1]}|"
        f"{protocol}"
    )

    return key


df["Session_Key"] = df.apply(
    create_bidirectional_session,
    axis=1
)

# ============================================================
# 6. SESSION ID
# ============================================================

df["Session_ID"] = df["Session_Key"].apply(
    lambda x: hashlib.md5(
        x.encode()
    ).hexdigest()[:12]
)

# ============================================================
# 7. SUSUN KOLOM
# ============================================================

session_columns = [
    "Session_ID",
    "Session_Key",
    "Src IP",
    "Src Port",
    "Dst IP",
    "Dst Port",
    "Protocol",
    "Timestamp",
    "RF_Prediction",
    "RF_Confidence",
    "Label"
]

session_columns = [
    col for col in session_columns
    if col in df.columns
]

sessions = df[session_columns].copy()

# ============================================================
# 8. URUTKAN WAKTU
# ============================================================

sessions = sessions.sort_values(
    by="Timestamp"
)

# ============================================================
# 9. SIMPAN
# ============================================================

sessions.to_csv(
    OUTPUT_FILE,
    index=False
)

# ============================================================
# 10. HASIL
# ============================================================

print("\nRF Session berhasil dibuat.")

print(f"Jumlah flow    : {len(sessions)}")

print(
    f"Jumlah session : "
    f"{sessions['Session_ID'].nunique()}"
)

print("\nDistribusi RF Prediction:")

print(
    sessions["RF_Prediction"].value_counts()
)

print("\nContoh session:")

print(
    sessions.head(10).to_string(index=False)
)

print(f"\nFile disimpan:")
print(OUTPUT_FILE)

print("\n" + "=" * 70)
print("RF SESSION FINAL SELESAI")
print("=" * 70)

