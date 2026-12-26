
import pandas as pd

rf = pd.read_csv("rf_sessions_hybrid.csv")
snort = pd.read_csv("snort_sessions_hybrid.csv")

# =====================================================
# Ambil kolom RF sesuai struktur file Anda
# =====================================================

rf_cols = [
    "Session_ID",
    "Hybrid_Key",
    "Src IP",
    "Src Port",
    "Dst IP",
    "Dst Port",
    "Protocol",
    "Timestamp",
    "Label",
    "RF_Prediction",
    "RF_Confidence"
]

# =====================================================
# Ambil kolom Snort
# =====================================================

snort_cols = [
    "Session_ID",
    "Hybrid_Key",
    "Src IP",
    "Src Port",
    "Dst IP",
    "Dst Port",
    "Protocol",
    "Timestamp",
    "Snort_Label"
]

rf = rf[rf_cols]
snort = snort[snort_cols]

# =====================================================
# Hilangkan duplikasi berdasarkan Hybrid_Key
# =====================================================

rf_unique = rf.drop_duplicates("Hybrid_Key").copy()
snort_unique = snort.drop_duplicates("Hybrid_Key").copy()

# =====================================================
# Merge berdasarkan Hybrid_Key
# =====================================================

merged = pd.merge(
    rf_unique,
    snort_unique,
    on="Hybrid_Key",
    how="inner",
    suffixes=("_RF", "_Snort")
)

print("=" * 50)
print("VALIDASI HYBRID MATCH")
print("=" * 50)

print("RF Hybrid_Key unik     :", rf_unique["Hybrid_Key"].nunique())
print("Snort Hybrid_Key unik  :", snort_unique["Hybrid_Key"].nunique())
print("Total MATCH            :", len(merged))

print("\nDistribusi Snort")
print(merged["Snort_Label"].value_counts())

print("\nDistribusi RF Prediction")
print(merged["RF_Prediction"].value_counts())

print("\nContoh 20 Matching\n")

print(
    merged[
        [
            "Hybrid_Key",
            "Label",
            "RF_Prediction",
            "RF_Confidence",
            "Snort_Label"
        ]
    ].head(20).to_string(index=False)
)

merged.to_csv("hybrid_session_matched.csv", index=False)

print("\nFile berhasil dibuat:")
print("hybrid_session_matched.csv")
