import pandas as pd
import glob
import matplotlib.pyplot as plt
import numpy as np

csv_files = glob.glob('CIC_IOT_Dataset2023/Merged*.csv')
file_chunks = []
for file in csv_files:
    with pd.read_csv(file, chunksize = 100000) as reader:
        for chunk in reader:
            file_chunks.append(chunk)
df = pd.concat(file_chunks, ignore_index=True)

print("Total Records: ", len(df))

#check for bad values
print("col: inf | nan")
for col in df.select_dtypes(include=np.number).columns:
    print(f"{col}: {np.isinf(df[col]).sum()} | {np.isnan(df[col]).sum()}")

def plot_distribution(value_counts):
    plt.figure(figsize=(10, 5))
    ax = value_counts.plot(kind="bar", color="skyblue")
    ax.bar_label(ax.containers[0], padding = 3, fmt="%.2e")
    plt.title("Distribution of Values")
    plt.xlabel("Values")
    plt.ylabel("Frequency")
    plt.show()

#get distribution of labels and plot
print(df["Label"].value_counts())
plot_distribution(df["Label"].value_counts(ascending = True))

#get distribution of labels in supercategories and plots
label_map = {
 "DDOS-ACK_FRAGMENTATION": "DDOS",
    "DDOS-HTTP_FLOOD": "DDOS",
    "DDOS-ICMP_FLOOD": "DDOS",
    "DDOS-ICMP_FRAGMENTATION": "DDOS",
    "DDOS-PSHACK_FLOOD": "DDOS",
    "DDOS-RSTFINFLOOD": "DDOS",
    "DDOS-SLOWLORIS": "DDOS",
    "DDOS-SYN_FLOOD": "DDOS",
    "DDOS-SYNONYMOUSIP_FLOOD": "DDOS",
    "DDOS-TCP_FLOOD": "DDOS",
    "DDOS-UDP_FLOOD": "DDOS",
    "DDOS-UDP_FRAGMENTATION": "DDOS",
    "DOS-HTTP_FLOOD": "BRUTE_FORCE",
    "DOS-SYN_FLOOD": "BRUTE_FORCE",
    "DOS-TCP_FLOOD": "BRUTE_FORCE",
    "DOS-UDP_FLOOD": "BRUTE_FORCE",
    "MIRAI-GREETH_FLOOD": "SPOOFING",
    "MIRAI-GREIP_FLOOD": "SPOOFING",
    "MIRAI-UDPPLAIN": "SPOOFING",
    "RECON-HOSTDISCOVERY": "DOS",
    "RECON-OSSCAN": "DOS",
    "RECON-PINGSWEEP": "DOS",
    "RECON-PORTSCAN": "DOS",
    "VULNERABILITYSCAN": "DOS",
    "DNS_SPOOFING": "RECON",
    "MITM-ARPSPOOFING": "RECON",
    "DICTIONARYBRUTEFORCE": "WEB_BASED",
    "BACKDOOR_MALWARE": "MIRAI",
    "BROWSERHIJACKING": "MIRAI",
    "COMMANDINJECTION": "MIRAI",
    "SQLINJECTION": "MIRAI",
    "UPLOADING_ATTACK": "MIRAI",
    "XSS": "MIRAI",
    "BENIGN": "BENIGN"
}

print(df["Label"].map(label_map).value_counts())
plot_distribution(df["Label"].map(label_map).value_counts(ascending = True))