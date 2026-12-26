import pandas as pd

# ============================================================
# CONFIG
# ============================================================

INPUT_FILE = "hybrid_sessions_union.csv"
OUTPUT_FILE = "hybrid_cascade_decision.csv"


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("CREATE HYBRID CASCADE")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print("\nInput file :", INPUT_FILE)
print("Jumlah session :", len(df))


# ============================================================
# NORMALIZE
# ============================================================

df["RF_Prediction"] = (
    df["RF_Prediction"]
    .astype("string")
    .str.strip()
)

df["Snort_Label"] = (
    df["Snort_Label"]
    .astype("string")
    .str.strip()
)

df["Match_Status"] = (
    df["Match_Status"]
    .astype("string")
    .str.strip()
)


# ============================================================
# IDENTIFIKASI ALERT SNORT
# ============================================================

# Jangan mengubah NaN menjadi Normal.
# NaN berarti tidak ada alert/record Snort.

df["Snort_Has_Alert"] = df["Snort_Label"].notna()


# ============================================================
# DETECTION SNORT
# ============================================================

df["Snort_Detection"] = df[
    "Snort_Has_Alert"
].apply(
    lambda x: "Attack" if x else "No Alert"
)


# ============================================================
# DETECTION RANDOM FOREST
# ============================================================

df["RF_Detection"] = df[
    "RF_Prediction"
].apply(
    lambda x:
        "Attack"
        if pd.notna(x) and x != "Normal"
        else "Normal"
)


# ============================================================
# HYBRID CASCADE DECISION
# ============================================================

def cascade_decision(row):

    # Tahap 1: Snort
    if row["Snort_Has_Alert"]:
        return "Attack"

    # Tahap 2: Random Forest
    if row["RF_Detection"] == "Attack":
        return "Attack"

    return "Normal"


df["Hybrid_Detection"] = df.apply(
    cascade_decision,
    axis=1
)


# ============================================================
# STAGE YANG MENENTUKAN
# ============================================================

def decision_stage(row):

    if row["Snort_Has_Alert"]:
        return "Snort"

    return "Random Forest"


df["Decision_Stage"] = df.apply(
    decision_stage,
    axis=1
)


# ============================================================
# SIMPAN
# ============================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("HASIL HYBRID CASCADE")
print("=" * 70)

print("\nTotal session :", len(df))

print("\nSnort:")
print(
    df["Snort_Detection"]
    .value_counts()
    .to_string()
)

print("\nRandom Forest:")
print(
    df["RF_Detection"]
    .value_counts()
    .to_string()
)

print("\nHybrid:")
print(
    df["Hybrid_Detection"]
    .value_counts()
    .to_string()
)


# ============================================================
# STAGE
# ============================================================

print("\nTahap yang menentukan keputusan Hybrid:")

print(
    df["Decision_Stage"]
    .value_counts()
    .to_string()
)


# ============================================================
# MATCH STATUS
# ============================================================

print("\nMatch Status:")

print(
    df["Match_Status"]
    .value_counts()
    .to_string()
)


# ============================================================
# KONTRIBUSI
# ============================================================

print("\n" + "=" * 70)
print("KONTRIBUSI HYBRID CASCADE")
print("=" * 70)

print("\nSnort Alert → Hybrid Attack :")

print(
    len(
        df[
            df["Snort_Has_Alert"]
            &
            (df["Hybrid_Detection"] == "Attack")
        ]
    )
)


print("\nSnort No Alert → RF Attack → Hybrid Attack :")

print(
    len(
        df[
            (~df["Snort_Has_Alert"])
            &
            (df["RF_Detection"] == "Attack")
        ]
    )
)


print("\nSnort No Alert → RF Normal → Hybrid Normal :")

print(
    len(
        df[
            (~df["Snort_Has_Alert"])
            &
            (df["RF_Detection"] == "Normal")
        ]
    )
)


# ============================================================
# CONTOH
# ============================================================

print("\n" + "=" * 70)
print("CONTOH HASIL CASCADE")
print("=" * 70)

cols = [
    "Hybrid_Key",
    "RF_Prediction",
    "Snort_Label",
    "Snort_Detection",
    "RF_Detection",
    "Hybrid_Detection",
    "Decision_Stage",
    "Match_Status"
]

print(
    df[cols]
    .head(20)
    .to_string(index=False)
)


# ============================================================
# SELESAI
# ============================================================

print("\n" + "=" * 70)
print("SELESAI")
print("=" * 70)

print("\nFile hasil:")
print(OUTPUT_FILE)
