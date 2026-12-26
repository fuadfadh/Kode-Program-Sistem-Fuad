import pandas as pd

# ============================================================
# CONFIG
# ============================================================

DATASET_FILE = "dataset_final.csv"
OUTPUT_FILE = "ground_truth_session.csv"


# ============================================================
# NORMALIZE
# ============================================================

def norm(value):
    if pd.isna(value):
        return ""

    return str(value).strip()


# ============================================================
# CANONICAL HYBRID KEY
# ============================================================

def make_hybrid_key(row):

    src_ip = norm(row["Src IP"])
    src_port = norm(row["Src Port"])

    dst_ip = norm(row["Dst IP"])
    dst_port = norm(row["Dst Port"])

    protocol = norm(row["Protocol"])

    endpoint1 = (src_ip, src_port)
    endpoint2 = (dst_ip, dst_port)

    endpoints = sorted([endpoint1, endpoint2])

    return (
        f"{endpoints[0][0]}|{endpoints[0][1]}|"
        f"{endpoints[1][0]}|{endpoints[1][1]}|"
        f"{protocol}"
    )


# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 60)
print("CREATE GROUND TRUTH SESSION")
print("=" * 60)

df = pd.read_csv(DATASET_FILE)

print("\nTotal flow :", len(df))


# ============================================================
# CREATE HYBRID KEY
# ============================================================

print("\nMembuat Hybrid_Key...")

df["Hybrid_Key"] = df.apply(
    make_hybrid_key,
    axis=1
)


# ============================================================
# GROUP PER SESSION
# ============================================================

grouped = (
    df.groupby("Hybrid_Key")
    .agg(
        Flow_Count=("Label", "size"),
        Label_Count=("Label", "nunique"),
        Labels=(
            "Label",
            lambda x: sorted(
                set(
                    x.astype(str)
                    .str.strip()
                )
            )
        )
    )
    .reset_index()
)


# ============================================================
# MULTICLASS GROUND TRUTH
# ============================================================

def determine_multiclass(labels):

    labels = set(labels)

    # Hanya Normal
    if labels == {"Normal"}:
        return "Normal"

    # Hanya satu jenis attack
    if len(labels) == 1:
        return list(labels)[0]

    # Campuran Normal + Attack
    if "Normal" in labels and len(labels) > 1:
        return "Attack"

    # Campuran beberapa attack
    return "Attack"


grouped["Ground_Truth_Label"] = grouped[
    "Labels"
].apply(determine_multiclass)


# ============================================================
# BINARY GROUND TRUTH
# ============================================================

grouped["Ground_Truth"] = grouped[
    "Ground_Truth_Label"
].apply(
    lambda x:
        "Normal"
        if x == "Normal"
        else "Attack"
)


# ============================================================
# SAVE
# ============================================================

grouped.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# STATISTICS
# ============================================================

print("\n" + "=" * 60)
print("GROUND TRUTH SESSION")
print("=" * 60)

print(
    "\nTotal Hybrid_Key :",
    len(grouped)
)

print(
    "\nGround truth tunggal :",
    (grouped["Label_Count"] == 1).sum()
)

print(
    "Ground truth campuran :",
    (grouped["Label_Count"] > 1).sum()
)


# ============================================================
# LABEL DISTRIBUTION
# ============================================================

print("\nDistribusi Ground Truth Multiclass:")

print(
    grouped["Ground_Truth_Label"]
    .value_counts()
    .to_string()
)


print("\nDistribusi Ground Truth Binary:")

print(
    grouped["Ground_Truth"]
    .value_counts()
    .to_string()
)


# ============================================================
# MIXED SESSION
# ============================================================

mixed = grouped[
    grouped["Label_Count"] > 1
].copy()

print("\n" + "=" * 60)
print("SESSION DENGAN LABEL CAMPURAN")
print("=" * 60)

print(
    "\nJumlah:",
    len(mixed)
)

if len(mixed) > 0:

    print(
        mixed[
            [
                "Hybrid_Key",
                "Flow_Count",
                "Labels",
                "Ground_Truth_Label",
                "Ground_Truth"
            ]
        ]
        .to_string(index=False)
    )


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 60)
print("SELESAI")
print("=" * 60)

print("\nFile:")
print(OUTPUT_FILE)
