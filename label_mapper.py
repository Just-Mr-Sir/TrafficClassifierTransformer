
def get_unique_int_labels(labels):
    return {label: idx for idx, label in enumerate(set(labels))}

def get_8_class_int_labels():
    return {
    "DDOS-ACK_FRAGMENTATION": 0,
    "DDOS-HTTP_FLOOD": 0,
    "DDOS-ICMP_FLOOD": 0,
    "DDOS-ICMP_FRAGMENTATION": 0,
    "DDOS-PSHACK_FLOOD": 0,
    "DDOS-RSTFINFLOOD": 0,
    "DDOS-SLOWLORIS": 0,
    "DDOS-SYN_FLOOD": 0,
    "DDOS-SYNONYMOUSIP_FLOOD": 0,
    "DDOS-TCP_FLOOD": 0,
    "DDOS-UDP_FLOOD": 0,
    "DDOS-UDP_FRAGMENTATION": 0,
    "DOS-HTTP_FLOOD": 1,
    "DOS-SYN_FLOOD": 1,
    "DOS-TCP_FLOOD": 1,
    "DOS-UDP_FLOOD": 1,
    "MIRAI-GREETH_FLOOD": 2,
    "MIRAI-GREIP_FLOOD": 2,
    "MIRAI-UDPPLAIN": 2,
    "RECON-HOSTDISCOVERY": 3,
    "RECON-OSSCAN": 3,
    "RECON-PINGSWEEP": 3,
    "RECON-PORTSCAN": 3,
    "VULNERABILITYSCAN": 3,
    "DNS_SPOOFING": 4,
    "MITM-ARPSPOOFING": 4,
    "DICTIONARYBRUTEFORCE": 5,
    "BACKDOOR_MALWARE": 6,
    "BROWSERHIJACKING": 6,
    "COMMANDINJECTION": 6,
    "SQLINJECTION": 6,
    "UPLOADING_ATTACK": 6,
    "XSS": 6,
    "BENIGN": 7
}