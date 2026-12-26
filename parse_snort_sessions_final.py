import pandas as pd
import os
import hashlib

BASE_DIR = os.path.expanduser("~/Downloads/data fiks")

ATTACK_FOLDERS = {
    "BruteForce": "bruteforce_fiks",
    "HTTPFlood": "httpflood_fiks",
    "PortScan": "portscan_fiks",
    "SQL Injection": "sql injection"
}

OUTPUT = "snort_sessions_final.csv"

records = []

print("=" * 60)
print("PEMBENTUKAN SNORT SESSION FINAL")
print("=" * 60)

for attack_label, folder in ATTACK_FOLDERS.items():

    alert_file = os.path.join(BASE_DIR, folder, "alert")

    print(f"\nMemproses: {attack_label}")
    print(f"File     : {alert_file}")

    if not os.path.exists(alert_file):
        print("PERINGATAN: file alert tidak ditemukan")
        continue

    count = 0

    with open(alert_file, "r", errors="ignore") as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            parts = line.split(",")

            if len(parts) < 15:
                continue

            try:
                timestamp_raw = parts[0].strip()

                timestamp = pd.to_datetime(
                    timestamp_raw,
                    format="%m/%d/%y-%H:%M:%S.%f",
                    errors="coerce"
                )

                if pd.isna(timestamp):
                    continue

                # Normalisasi waktu Snort +1 jam
                timestamp = timestamp + pd.Timedelta(hours=1)

                generator_id = parts[1].strip()
                signature_id = parts[2].strip()
                revision = parts[3].strip()

                alert_message = parts[4].strip().strip('"')

                protocol = parts[5].strip().upper()

                src_ip = parts[6].strip()
                src_port = parts[7].strip()

                dst_ip = parts[8].strip()
                dst_port = parts[9].strip()

                classification = parts[12].strip()

                priority = parts[13].strip()

                event_type = parts[14].strip()

                action = parts[15].strip() if len(parts) > 15 else ""

                # Konversi protocol
                if protocol == "TCP":
                    protocol_num = 6
                elif protocol == "UDP":
                    protocol_num = 17
                elif protocol == "ICMP":
                    protocol_num = 1
                else:
                    protocol_num = 0

                # Session key
                session_key = (
                    f"{src_ip}|{src_port}|"
                    f"{dst_ip}|{dst_port}|"
                    f"{protocol_num}"
                )

                session_id = hashlib.md5(
                    session_key.encode()
                ).hexdigest()[:12]

                records.append({
                    "Session_ID": session_id,
                    "Session_Key": session_key,
                    "Src IP": src_ip,
                    "Src Port": int(src_port) if src_port.isdigit() else 0,
                    "Dst IP": dst_ip,
                    "Dst Port": int(dst_port) if dst_port.isdigit() else 0,
                    "Protocol": protocol_num,
                    "Timestamp": timestamp,
                    "Snort_Alert": alert_message,
                    "Signature_ID": signature_id,
                    "Classification": classification,
                    "Priority": priority,
                    "Event_Type": event_type,
                    "Action": action,
                    "Snort_Label": attack_label
                })

                count += 1

            except Exception:
                continue

    print(f"Jumlah alert: {count}")


# ============================================================
# DATAFRAME
# ============================================================

df = pd.DataFrame(records)

if df.empty:
    print("\nTidak ada data Snort yang berhasil diproses.")
    exit()

df = df.sort_values("Timestamp").reset_index(drop=True)

# Simpan
df.to_csv(OUTPUT, index=False)

print("\n" + "=" * 60)
print("HASIL PEMBENTUKAN SNORT SESSION")
print("=" * 60)

print(f"Jumlah alert/session : {len(df)}")

print("\nDistribusi Snort Label:")
print(df["Snort_Label"].value_counts())

print("\nContoh data:")
print(df.head(10).to_string(index=False))

print("\nFile disimpan:")
print(OUTPUT)

print("=" * 60)
print("PEMBENTUKAN SNORT SESSION SELESAI")
print("=" * 60)
