import pandas as pd

RF_FILE = "rf_sessions_final.csv"
SNORT_FILE = "snort_sessions_final.csv"

rf = pd.read_csv(RF_FILE)
snort = pd.read_csv(SNORT_FILE)


def make_hybrid_key(row):
    ep1 = (str(row["Src IP"]), int(row["Src Port"]))
    ep2 = (str(row["Dst IP"]), int(row["Dst Port"]))

    if ep1 <= ep2:
        first = ep1
        second = ep2
    else:
        first = ep2
        second = ep1

    return f"{first[0]}|{first[1]}|{second[0]}|{second[1]}|{int(row['Protocol'])}"


rf["Hybrid_Key"] = rf.apply(make_hybrid_key, axis=1)
snort["Hybrid_Key"] = snort.apply(make_hybrid_key, axis=1)

rf.to_csv("rf_sessions_hybrid.csv", index=False)
snort.to_csv("snort_sessions_hybrid.csv", index=False)

print("===================================")
print("HYBRID KEY")
print("===================================")

print("RF session              :", len(rf))
print("RF Hybrid_Key unik      :", rf["Hybrid_Key"].nunique())

print("Snort session            :", len(snort))
print("Snort Hybrid_Key unik   :", snort["Hybrid_Key"].nunique())

rf_keys = set(rf["Hybrid_Key"])
snort_keys = set(snort["Hybrid_Key"])

print()
print("Hybrid_Key RF & Snort   :", len(rf_keys & snort_keys))
print("Hanya RF                :", len(rf_keys - snort_keys))
print("Hanya Snort             :", len(snort_keys - rf_keys))

print()
print("Contoh Hybrid_Key:")
print(rf[["Session_ID", "Session_Key", "Hybrid_Key"]].head(10).to_string(index=False))
