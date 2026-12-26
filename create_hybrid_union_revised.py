import pandas as pd
from pathlib import Path

# ============================================================
# KONFIGURASI
# ============================================================

# Sesuaikan nama file dengan hasil script pembentukan sesi.
RF_FILE = "rf_sessions_final.csv"
SNORT_FILE = "snort_sessions_hybrid.csv"
OUTPUT_FILE = "hybrid_sessions_union.csv"

# Dua sesi hanya dapat dipasangkan jika jarak waktu antarintervalnya
# tidak lebih dari nilai ini. Validasi berdasarkan waktu eksperimen.
MATCH_TOLERANCE_SECONDS = 5

# Isi nama kolom pembeda eksperimen jika tersedia pada KEDUA file,
# misalnya "Experiment_ID". Jika None, keduanya dianggap satu eksperimen.
# Jangan gunakan None jika file berisi beberapa eksperimen/PCAP.
EXPERIMENT_COLUMN = "Experiment_ID"


# ============================================================
# FUNGSI NORMALISASI
# ============================================================

def norm(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


def norm_port(value):
    if pd.isna(value):
        return ""
    try:
        number = float(value)
        if number.is_integer():
            return str(int(number))
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def make_flow_key(row):
    """Membuat kunci aliran dua arah berdasarkan endpoint dan protokol."""
    endpoint_a = (norm(row["Src IP"]), norm_port(row["Src Port"]))
    endpoint_b = (norm(row["Dst IP"]), norm_port(row["Dst Port"]))
    endpoint_a, endpoint_b = sorted((endpoint_a, endpoint_b))
    protocol = norm(row["Protocol"]).upper()

    return (
        f"{endpoint_a[0]}|{endpoint_a[1]}|"
        f"{endpoint_b[0]}|{endpoint_b[1]}|{protocol}"
    )


def find_time_columns(df, source_name):
    """
    Mendukung format keluaran sesi:
    - Session_Start dan Session_End
    atau format lama:
    - Timestamp (dianggap sebagai satu titik waktu).
    """
    if "Session_Start" in df.columns:
        start_col = "Session_Start"
    elif "Timestamp" in df.columns:
        start_col = "Timestamp"
    else:
        raise ValueError(
            f"{source_name} harus memiliki Session_Start atau Timestamp."
        )

    if "Session_End" in df.columns:
        end_col = "Session_End"
    else:
        end_col = start_col

    return start_col, end_col


def prepare_data(df, source_name):
    required = [
        "Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol"
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"Kolom wajib pada {source_name} tidak ditemukan: {missing}"
        )

    start_col, end_col = find_time_columns(df, source_name)
    df = df.copy()

    df["_Start"] = pd.to_datetime(df[start_col], errors="coerce", format="mixed")
    df["_End"] = pd.to_datetime(df[end_col], errors="coerce", format="mixed")

    # Jika waktu akhir kosong/tidak valid, gunakan waktu mulai.
    df["_End"] = df["_End"].fillna(df["_Start"])

    if EXPERIMENT_COLUMN is not None:
        if EXPERIMENT_COLUMN not in df.columns:
            raise ValueError(
                f"Kolom eksperimen '{EXPERIMENT_COLUMN}' tidak ditemukan "
                f"pada {source_name}. Pastikan kolom ini tersedia di kedua file."
            )
        df["_Experiment"] = df[EXPERIMENT_COLUMN].astype(str).str.strip()
    else:
        df["_Experiment"] = "EXPERIMENT_1"

    df["_Flow_Key"] = df.apply(make_flow_key, axis=1)
    df["_Source_Row"] = range(len(df))

    invalid_time = df["_Start"].isna()
    if invalid_time.any():
        print(
            f"PERINGATAN: {source_name} memiliki "
            f"{int(invalid_time.sum())} baris dengan waktu tidak valid. "
            "Baris tersebut tidak akan dicocokkan."
        )

    return df


def interval_gap_seconds(start_a, end_a, start_b, end_b):
    """Jarak antarinterval; 0 jika kedua interval saling tumpang tindih."""
    if end_a < start_b:
        return (start_b - end_a).total_seconds()
    if end_b < start_a:
        return (start_a - end_b).total_seconds()
    return 0.0


# ============================================================
# PEMBENTUKAN HYBRID UNION
# ============================================================

def main():
    if MATCH_TOLERANCE_SECONDS < 0:
        raise ValueError("MATCH_TOLERANCE_SECONDS tidak boleh negatif.")

    if not Path(RF_FILE).exists():
        raise FileNotFoundError(f"File RF tidak ditemukan: {RF_FILE}")
    if not Path(SNORT_FILE).exists():
        raise FileNotFoundError(f"File Snort tidak ditemukan: {SNORT_FILE}")

    rf_raw = pd.read_csv(RF_FILE)
    snort_raw = pd.read_csv(SNORT_FILE)

    print("=" * 65)
    print("CREATE HYBRID UNION - SESSION AND TIME MATCHING")
    print("=" * 65)
    print(f"RF input    : {RF_FILE} ({len(rf_raw)} baris)")
    print(f"Snort input : {SNORT_FILE} ({len(snort_raw)} baris)")

    rf = prepare_data(rf_raw, "RF")
    snort = prepare_data(snort_raw, "Snort")

    # Identifikasi kolom prediksi/label Snort untuk pemeriksaan.
    if "RF_Prediction" not in rf.columns:
        raise ValueError("Kolom RF_Prediction tidak ditemukan pada file RF.")
    if "Snort_Label" not in snort.columns:
        raise ValueError("Kolom Snort_Label tidak ditemukan pada file Snort.")

    # Buat seluruh kandidat pasangan hanya untuk eksperimen dan flow yang sama.
    # Tidak ada drop_duplicates: setiap sesi tetap dipertahankan.
    candidates = []

    snort_groups = {}
    for snort_idx, srow in snort.iterrows():
        if pd.isna(srow["_Start"]):
            continue
        key = (srow["_Experiment"], srow["_Flow_Key"])
        snort_groups.setdefault(key, []).append((snort_idx, srow))

    for rf_idx, rrow in rf.iterrows():
        if pd.isna(rrow["_Start"]):
            continue

        key = (rrow["_Experiment"], rrow["_Flow_Key"])
        possible = snort_groups.get(key, [])

        for snort_idx, srow in possible:
            gap = interval_gap_seconds(
                rrow["_Start"], rrow["_End"],
                srow["_Start"], srow["_End"]
            )
            if gap <= MATCH_TOLERANCE_SECONDS:
                candidates.append((gap, rf_idx, snort_idx))

    # Pasangkan secara greedy dari kandidat dengan jarak waktu terkecil.
    # Setiap sesi RF dan Snort hanya boleh dipasangkan satu kali.
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))

    matched_rf = set()
    matched_snort = set()
    pairs = []

    for gap, rf_idx, snort_idx in candidates:
        if rf_idx in matched_rf or snort_idx in matched_snort:
            continue
        matched_rf.add(rf_idx)
        matched_snort.add(snort_idx)
        pairs.append((rf_idx, snort_idx, gap))

    # Susun hasil pasangan, RF-only, dan Snort-only.
    output_rows = []

    def add_output_row(rf_idx=None, snort_idx=None, gap=None):
        row = {}

        if rf_idx is not None:
            r = rf.loc[rf_idx]
            for col in rf.columns:
                if not col.startswith("_"):
                    row[f"RF_{col}"] = r[col]
        else:
            for col in rf.columns:
                if not col.startswith("_"):
                    row[f"RF_{col}"] = pd.NA

        if snort_idx is not None:
            s = snort.loc[snort_idx]
            for col in snort.columns:
                if not col.startswith("_"):
                    row[f"Snort_{col}"] = s[col]
        else:
            for col in snort.columns:
                if not col.startswith("_"):
                    row[f"Snort_{col}"] = pd.NA

        if rf_idx is not None and snort_idx is not None:
            row["Match_Status"] = "RF+Snort"
            row["Match_Time_Gap_Seconds"] = gap
        elif rf_idx is not None:
            row["Match_Status"] = "RF-only"
            row["Match_Time_Gap_Seconds"] = pd.NA
        else:
            row["Match_Status"] = "Snort-only"
            row["Match_Time_Gap_Seconds"] = pd.NA

        output_rows.append(row)

    for rf_idx, snort_idx, gap in pairs:
        add_output_row(rf_idx, snort_idx, gap)

    for rf_idx in rf.index:
        if rf_idx not in matched_rf:
            add_output_row(rf_idx=rf_idx)

    for snort_idx in snort.index:
        if snort_idx not in matched_snort:
            add_output_row(snort_idx=snort_idx)

    hybrid = pd.DataFrame(output_rows)

    if not hybrid.empty:
        hybrid = hybrid.sort_values(
            ["Match_Status"], kind="stable"
        ).reset_index(drop=True)

    hybrid.to_csv(OUTPUT_FILE, index=False)

    print("\n" + "=" * 65)
    print("HASIL HYBRID UNION")
    print("=" * 65)
    print(f"Total sesi RF             : {len(rf)}")
    print(f"Total sesi Snort          : {len(snort)}")
    print(f"Sesi RF+Snort cocok       : {len(pairs)}")
    print(f"Sesi RF-only              : {len(rf) - len(matched_rf)}")
    print(f"Sesi Snort-only           : {len(snort) - len(matched_snort)}")
    print(f"Total baris union         : {len(hybrid)}")
    print(f"Toleransi pencocokan      : {MATCH_TOLERANCE_SECONDS} detik")
    print(f"File output               : {OUTPUT_FILE}")

    if EXPERIMENT_COLUMN is None:
        print(
            "\nPERINGATAN: EXPERIMENT_COLUMN=None. Semua baris dianggap "
            "berasal dari satu eksperimen. Jika terdapat beberapa eksperimen "
            "atau PCAP, tambahkan Experiment_ID pada kedua file dan atur "
            "EXPERIMENT_COLUMN."
        )

    print(
        "\nPENTING: sesi hanya dipasangkan jika Flow_Key, Experiment_ID, "
        "dan interval waktunya sesuai. RF-only atau Snort-only tidak "
        "otomatis berarti Normal atau Attack; status tersebut hanya "
        "menunjukkan tidak ditemukan pasangan pada file lainnya."
    )


if __name__ == "__main__":
    main()
