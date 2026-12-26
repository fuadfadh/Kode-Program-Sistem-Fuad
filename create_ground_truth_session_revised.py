
import hashlib
from pathlib import Path
import pandas as pd

# ============================================================
# KONFIGURASI
# ============================================================

DATASET_FILE = "dataset_final.csv"
OUTPUT_FILE = "ground_truth_session.csv"

# Harus sama dengan SESSION_TIMEOUT_SECONDS pada script RF.
SESSION_TIMEOUT_SECONDS = 5

# Jika dataset berisi beberapa eksperimen/PCAP,
# isi dengan nama kolom pembeda, misalnya "Experiment_ID".
# Jika tidak tersedia, gunakan None.
EXPERIMENT_COLUMN = None


# ============================================================
# NORMALISASI
# ============================================================

def norm(value):
    if pd.isna(value):
        return "UNKNOWN"
    return str(value).strip()


def norm_port(value):
    if pd.isna(value):
        return "UNKNOWN"

    try:
        number = float(value)
        if number.is_integer():
            return str(int(number))
    except (TypeError, ValueError):
        pass

    return str(value).strip()


# ============================================================
# MEMBUAT FLOW KEY DUA ARAH
# ============================================================

def make_flow_key(row):

    endpoint_a = (
        norm(row["Src IP"]),
        norm_port(row["Src Port"])
    )

    endpoint_b = (
        norm(row["Dst IP"]),
        norm_port(row["Dst Port"])
    )

    endpoint_a, endpoint_b = sorted(
        [endpoint_a, endpoint_b]
    )

    protocol = norm(row["Protocol"]).upper()

    return (
        f"{endpoint_a[0]}:{endpoint_a[1]}|"
        f"{endpoint_b[0]}:{endpoint_b[1]}|"
        f"{protocol}"
    )


# ============================================================
# MEMBUAT SESSION ID
# ============================================================

def make_session_id(session_key):

    return hashlib.md5(
        session_key.encode("utf-8")
    ).hexdigest()[:16]


# ============================================================
# MENENTUKAN LABEL GROUND TRUTH
# ============================================================

def determine_label(labels):

    labels = sorted(
        set(
            str(x).strip()
            for x in labels
            if pd.notna(x)
        )
    )

    if not labels:
        return "Unknown_Label"

    # Semua trafik Normal
    if labels == ["Normal"]:
        return "Normal"

    # Hanya satu jenis serangan
    if len(labels) == 1:
        return labels[0]

    # Terdapat lebih dari satu label
    return "Mixed"


def determine_binary_label(label):

    if label == "Normal":
        return "Normal"

    return "Attack"


# ============================================================
# PROSES UTAMA
# ============================================================

def main():

    if not Path(DATASET_FILE).exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {DATASET_FILE}"
        )

    if SESSION_TIMEOUT_SECONDS <= 0:
        raise ValueError(
            "SESSION_TIMEOUT_SECONDS harus lebih besar dari 0."
        )

    df = pd.read_csv(DATASET_FILE)

    required_columns = [
        "Src IP",
        "Src Port",
        "Dst IP",
        "Dst Port",
        "Protocol",
        "Timestamp",
        "Label"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Kolom tidak ditemukan: {missing}"
        )

    if df.empty:
        raise ValueError("Dataset kosong.")

    print("=" * 60)
    print("CREATE GROUND TRUTH SESSION")
    print("=" * 60)

    print("\nTotal flow:", len(df))

    # ========================================================
    # NORMALISASI DATA
    # ========================================================

    df = df.copy()

    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"],
        errors="coerce",
        format="mixed"
    )

    df["Label"] = (
        df["Label"]
        .astype(str)
        .str.strip()
    )

    # ========================================================
    # IDENTITAS EKSPERIMEN
    # ========================================================

    if EXPERIMENT_COLUMN is not None:

        if EXPERIMENT_COLUMN not in df.columns:
            raise ValueError(
                f"Kolom {EXPERIMENT_COLUMN} tidak ditemukan."
            )

        df["Experiment_ID"] = (
            df[EXPERIMENT_COLUMN]
            .astype(str)
            .str.strip()
        )

    else:

        df["Experiment_ID"] = "EXPERIMENT_1"

    # ========================================================
    # MEMBUAT FLOW KEY
    # ========================================================

    print("\nMembuat Flow_Key...")

    df["Flow_Key"] = df.apply(
        make_flow_key,
        axis=1
    )

    # ========================================================
    # MEMISAHKAN TIMESTAMP VALID DAN INVALID
    # ========================================================

    valid = df[
        df["Timestamp"].notna()
    ].copy()

    invalid = df[
        df["Timestamp"].isna()
    ].copy()

    # ========================================================
    # PEMBENTUKAN SESI BERDASARKAN WAKTU
    # ========================================================

    valid = valid.sort_values(
        [
            "Experiment_ID",
            "Flow_Key",
            "Timestamp"
        ],
        kind="stable"
    )

    group_columns = [
        "Experiment_ID",
        "Flow_Key"
    ]

    valid["Time_Gap_Seconds"] = (
        valid.groupby(group_columns)["Timestamp"]
        .diff()
        .dt.total_seconds()
    )

    valid["New_Session"] = (
        valid["Time_Gap_Seconds"].isna()
        |
        (
            valid["Time_Gap_Seconds"]
            > SESSION_TIMEOUT_SECONDS
        )
    )

    valid["Session_Number"] = (
        valid.groupby(group_columns)["New_Session"]
        .cumsum()
        .astype(int)
    )

    # ========================================================
    # MEMBUAT SESSION KEY
    # ========================================================

    valid["Session_Key"] = (
        valid["Experiment_ID"].astype(str)
        + "|"
        + valid["Flow_Key"].astype(str)
        + "|SESSION_"
        + valid["Session_Number"].astype(str)
    )

    valid["Session_ID"] = (
        valid["Session_Key"]
        .apply(make_session_id)
    )

    # ========================================================
    # TIMESTAMP INVALID
    # ========================================================

    # Setiap record dengan timestamp invalid dibuat
    # sebagai sesi tersendiri agar tidak tercampur.

    if not invalid.empty:

        invalid["Session_Key"] = [
            f"{experiment}|INVALID_TIMESTAMP|ROW_{index}"
            for index, experiment in zip(
                invalid.index,
                invalid["Experiment_ID"]
            )
        ]

        invalid["Session_ID"] = (
            invalid["Session_Key"]
            .apply(make_session_id)
        )

    # ========================================================
    # MENGGABUNGKAN DATA
    # ========================================================

    prepared = pd.concat(
        [valid, invalid],
        ignore_index=True,
        sort=False
    )

    # ========================================================
    # AGREGASI GROUND TRUTH PER SESI
    # ========================================================

    session_rows = []

    for session_id, group in prepared.groupby(
        "Session_ID",
        sort=False
    ):

        group = group.sort_values(
            "Timestamp",
            kind="stable",
            na_position="last"
        )

        first = group.iloc[0]
        last = group.iloc[-1]

        original_labels = sorted(
            set(
                group["Label"]
                .dropna()
                .astype(str)
                .str.strip()
            )
        )

        multiclass_label = determine_label(
            original_labels
        )

        binary = determine_binary_label(
            multiclass_label
        )

        session_rows.append({

            "Session_ID": session_id,

            "Session_Key": first["Session_Key"],

            "Experiment_ID": first["Experiment_ID"],

            "Flow_Key": first["Flow_Key"],

            "Src IP": first["Src IP"],

            "Src Port": first["Src Port"],

            "Dst IP": first["Dst IP"],

            "Dst Port": first["Dst Port"],

            "Protocol": first["Protocol"],

            "Session_Start": first["Timestamp"],

            "Session_End": last["Timestamp"],

            "Flow_Count": len(group),

            "Label_Count": len(original_labels),

            "Original_Labels": ";".join(
                original_labels
            ),

            "Ground_Truth_Label": multiclass_label,

            "Ground_Truth": binary,

            "Timestamp_Status": (
                "VALID"
                if pd.notna(first["Timestamp"])
                else "INVALID"
            )

        })

    result = pd.DataFrame(session_rows)

    # ========================================================
    # SORTING
    # ========================================================

    if not result.empty:

        result = result.sort_values(
            [
                "Experiment_ID",
                "Session_Start",
                "Session_ID"
            ],
            na_position="last",
            kind="stable"
        ).reset_index(drop=True)

    # ========================================================
    # SIMPAN HASIL
    # ========================================================

    result.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # ========================================================
    # STATISTIK
    # ========================================================

    print("\n" + "=" * 60)
    print("HASIL GROUND TRUTH SESSION")
    print("=" * 60)

    print("\nTotal flow input:", len(df))

    print(
        "Total sesi ground truth:",
        len(result)
    )

    print(
        "Timestamp valid:",
        len(valid)
    )

    print(
        "Timestamp invalid:",
        len(invalid)
    )

    print(
        "Session timeout:",
        SESSION_TIMEOUT_SECONDS,
        "detik"
    )

    print("\nDistribusi Ground Truth Multiclass:")

    print(
        result["Ground_Truth_Label"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nDistribusi Ground Truth Binary:")

    print(
        result["Ground_Truth"]
        .value_counts(dropna=False)
        .to_string()
    )

    # ========================================================
    # PEMERIKSAAN LABEL CAMPURAN
    # ========================================================

    mixed = result[
        result["Ground_Truth_Label"] == "Mixed"
    ].copy()

    print(
        "\nJumlah sesi dengan label campuran:",
        len(mixed)
    )

    if not mixed.empty:

        print("\nContoh sesi dengan label campuran:")

        print(
            mixed[
                [
                    "Session_ID",
                    "Flow_Count",
                    "Original_Labels",
                    "Ground_Truth_Label",
                    "Ground_Truth"
                ]
            ]
            .head(20)
            .to_string(index=False)
        )

    # ========================================================
    # FINAL
    # ========================================================

    print("\n" + "=" * 60)
    print("PROSES SELESAI")
    print("=" * 60)

    print("\nFile berhasil dibuat:")
    print(OUTPUT_FILE)

    if EXPERIMENT_COLUMN is None:

        print(
            "\nPERINGATAN: seluruh data dianggap berasal "
            "dari satu eksperimen."
        )

        print(
            "Jika dataset berasal dari beberapa eksperimen "
            "atau PCAP, gunakan kolom Experiment_ID."
        )

    print(
        "\nCATATAN: SESSION_TIMEOUT_SECONDS harus sama "
        "dengan script pembentukan sesi Random Forest."
    )


if __name__ == "__main__":
    main()
