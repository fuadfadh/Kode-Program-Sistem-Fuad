import hashlib
from pathlib import Path
import pandas as pd

# Konfigurasi
INPUT_FILE = "rf_predictions_final.csv"
OUTPUT_FILE = "rf_sessions_final.csv"

# Nilai awal; validasi dengan jeda waktu aktual pada data eksperimen.
SESSION_TIMEOUT_SECONDS = 5

# Jika beberapa eksperimen/PCAP digabung, isi dengan nama kolom pembeda,
# misalnya "Experiment_ID". Jika None, data dianggap satu eksperimen.
EXPERIMENT_COLUMN = None


def norm(value):
    return "UNKNOWN" if pd.isna(value) else str(value).strip()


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


def make_flow_key(row):
    """Kunci dua arah: A->B dan B->A dianggap pasangan endpoint yang sama."""
    a = (norm(row["Src IP"]), norm_port(row["Src Port"]))
    b = (norm(row["Dst IP"]), norm_port(row["Dst Port"]))
    a, b = sorted((a, b))
    protocol = norm(row["Protocol"]).upper()
    return f"{a[0]}:{a[1]}|{b[0]}:{b[1]}|{protocol}"


def make_id(value):
    return hashlib.md5(value.encode("utf-8")).hexdigest()[:16]


def majority(series):
    values = series.dropna().astype(str)
    if values.empty:
        return None
    counts = values.value_counts()
    if len(counts) > 1 and counts.iloc[0] == counts.iloc[1]:
        return "Mixed"
    return counts.index[0]


def aggregate_session(group):
    group = group.sort_values("Timestamp", kind="stable", na_position="last")
    first, last = group.iloc[0], group.iloc[-1]

    result = {
        "Session_ID": first["Session_ID"],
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
        "RF_Prediction": majority(group["RF_Prediction"]),
    }

    confidence = pd.to_numeric(group["RF_Confidence"], errors="coerce")
    result["RF_Confidence_Mean"] = confidence.mean()
    result["RF_Confidence_Min"] = confidence.min()
    result["RF_Confidence_Max"] = confidence.max()

    if "Label" in group.columns:
        result["Ground_Truth_Label"] = majority(group["Label"])

    return result


def main():
    if not Path(INPUT_FILE).exists():
        raise FileNotFoundError(f"File input tidak ditemukan: {INPUT_FILE}")
    if SESSION_TIMEOUT_SECONDS <= 0:
        raise ValueError("SESSION_TIMEOUT_SECONDS harus lebih besar dari 0.")

    df = pd.read_csv(INPUT_FILE)
    required = [
        "Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol",
        "Timestamp", "RF_Prediction", "RF_Confidence",
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")
    if df.empty:
        raise ValueError("File input kosong.")

    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"], errors="coerce", format="mixed"
    )

    if EXPERIMENT_COLUMN is not None:
        if EXPERIMENT_COLUMN not in df.columns:
            raise ValueError(f"Kolom eksperimen tidak ditemukan: {EXPERIMENT_COLUMN}")
        df["Experiment_ID"] = df[EXPERIMENT_COLUMN].astype(str)
    else:
        df["Experiment_ID"] = "EXPERIMENT_1"

    df["Flow_Key"] = df.apply(make_flow_key, axis=1)

    valid = df[df["Timestamp"].notna()].copy()
    invalid = df[df["Timestamp"].isna()].copy()

    valid = valid.sort_values(
        ["Experiment_ID", "Flow_Key", "Timestamp"], kind="stable"
    )
    group_cols = ["Experiment_ID", "Flow_Key"]

    valid["Gap_Seconds"] = (
        valid.groupby(group_cols)["Timestamp"].diff().dt.total_seconds()
    )
    valid["New_Session"] = (
        valid["Gap_Seconds"].isna()
        | (valid["Gap_Seconds"] > SESSION_TIMEOUT_SECONDS)
    )
    valid["Session_Number"] = (
        valid.groupby(group_cols)["New_Session"].cumsum().astype(int)
    )
    valid["Session_Key"] = (
        valid["Experiment_ID"].astype(str) + "|" +
        valid["Flow_Key"].astype(str) + "|SESSION_" +
        valid["Session_Number"].astype(str)
    )
    valid["Session_ID"] = valid["Session_Key"].map(make_id)

    # Timestamp tidak valid dibuat sebagai sesi individual, tidak digabung.
    if not invalid.empty:
        invalid = invalid.copy()
        invalid["Session_Key"] = [
            f"{exp}|INVALID_TIMESTAMP|ROW_{idx}"
            for idx, exp in zip(invalid.index, invalid["Experiment_ID"])
        ]
        invalid["Session_ID"] = invalid["Session_Key"].map(make_id)

    prepared = pd.concat([valid, invalid], ignore_index=True, sort=False)

    rows = [
        aggregate_session(group)
        for _, group in prepared.groupby("Session_ID", sort=False)
    ]
    sessions = pd.DataFrame(rows)

    if not sessions.empty:
        sessions["Timestamp_Status"] = sessions["Session_Start"].apply(
            lambda value: "VALID" if pd.notna(value) else "INVALID"
        )
        sessions = sessions.sort_values(
            ["Experiment_ID", "Session_Start", "Session_ID"],
            na_position="last", kind="stable"
        ).reset_index(drop=True)

    sessions.to_csv(OUTPUT_FILE, index=False)

    print("Pembuatan sesi selesai.")
    print(f"Jumlah record input      : {len(df)}")
    print(f"Jumlah sesi hasil        : {len(sessions)}")
    print(f"Record timestamp valid   : {len(valid)}")
    print(f"Record timestamp invalid : {len(invalid)}")
    print(f"Session timeout          : {SESSION_TIMEOUT_SECONDS} detik")
    print(f"File output              : {OUTPUT_FILE}")

    if EXPERIMENT_COLUMN is None:
        print(
            "PERINGATAN: data dianggap berasal dari satu eksperimen. "
            "Jika beberapa eksperimen/PCAP digabung, tambahkan kolom "
            "Experiment_ID dan atur EXPERIMENT_COLUMN."
        )
    print(
        "CATATAN: timeout 5 detik hanya nilai awal. Validasi berdasarkan "
        "jeda waktu dan karakteristik trafik sebelum evaluasi akhir."
    )


if __name__ == "__main__":
    main()
