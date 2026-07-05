"""Generate reproducible synthetic network-flow data."""

import random
import pandas as pd
import numpy as np
from pathlib import Path

LABEL_NAMES = {
    0: "Normal",
    1: "DoS",
    2: "Reconnaissance",
    3: "Backdoor",
    4: "Exploits",
    5: "Fuzzers",
    6: "Generic",
}

PROTOCOLS = ["tcp", "udp", "icmp", "ospf", "arp"]
SERVICES  = ["http", "ftp", "ssh", "dns", "smtp", "pop3", "irc", "-"]
STATES    = ["FIN", "INT", "CON", "REQ", "RST", "CLO", "ECO", "PAR", "URN"]


def _normal_traffic() -> dict:
    return {
        "dur":          round(random.uniform(0.001, 60.0), 6),
        "proto":        random.choice(["tcp", "udp"]),
        "service":      random.choice(["http", "dns", "ftp", "ssh"]),
        "state":        random.choice(["FIN", "CON", "REQ"]),
        "spkts":        random.randint(1, 50),
        "dpkts":        random.randint(1, 50),
        "sbytes":       random.randint(100, 50000),
        "dbytes":       random.randint(100, 50000),
        "rate":         round(random.uniform(0.1, 100.0), 4),
        "sttl":         random.choice([64, 128, 255]),
        "dttl":         random.choice([64, 128, 255]),
        "sload":        round(random.uniform(0, 1e6), 2),
        "dload":        round(random.uniform(0, 1e6), 2),
        "sloss":        random.randint(0, 2),
        "dloss":        random.randint(0, 2),
        "sinpkt":       round(random.uniform(0.001, 10.0), 6),
        "dinpkt":       round(random.uniform(0.001, 10.0), 6),
        "sjit":         round(random.uniform(0, 5.0), 6),
        "djit":         round(random.uniform(0, 5.0), 6),
        "swin":         random.choice([0, 64, 255]),
        "dwin":         random.choice([0, 64, 255]),
        "stcpb":        random.randint(0, 1000000),
        "dtcpb":        random.randint(0, 1000000),
        "tcprtt":       round(random.uniform(0, 0.5), 6),
        "synack":       round(random.uniform(0, 0.5), 6),
        "ackdat":       round(random.uniform(0, 0.5), 6),
        "smean":        random.randint(50, 1500),
        "dmean":        random.randint(50, 1500),
        "trans_depth":  random.randint(0, 5),
        "response_body_len": random.randint(0, 50000),
        "ct_srv_src":   random.randint(1, 20),
        "ct_dst_ltm":   random.randint(1, 20),
        "ct_src_dport_ltm": random.randint(1, 10),
        "ct_dst_sport_ltm": random.randint(1, 10),
        "ct_dst_src_ltm":   random.randint(1, 20),
        "is_ftp_login": 0,
        "ct_ftp_cmd":   0,
        "ct_flw_http_mthd": random.randint(0, 5),
        "ct_src_ltm":   random.randint(1, 20),
        "ct_srv_dst":   random.randint(1, 20),
        "is_sm_ips_ports": 0,
        "label":        0,
        "attack_cat":   "Normal",
    }


def _attack_traffic(attack_id: int) -> dict:
    base = _normal_traffic()
    base["label"]      = attack_id
    base["attack_cat"] = LABEL_NAMES[attack_id]

    if attack_id == 1:  # DoS
        base["rate"]    = round(random.uniform(1000, 100000), 2)
        base["spkts"]   = random.randint(500, 10000)
        base["sbytes"]  = random.randint(500000, 5000000)
        base["sloss"]   = random.randint(10, 500)
        base["sload"]   = round(random.uniform(1e6, 1e9), 2)
        base["proto"]   = random.choice(["tcp", "udp", "icmp"])
        base["state"]   = random.choice(["INT", "RST"])

    elif attack_id == 2:  # Reconnaissance
        base["dpkts"]   = random.randint(1, 3)
        base["dbytes"]  = random.randint(0, 100)
        base["state"]   = random.choice(["REQ", "ECO", "URN"])
        base["ct_dst_ltm"] = random.randint(50, 255)
        base["ct_dst_src_ltm"] = random.randint(50, 200)
        base["proto"]   = random.choice(["tcp", "icmp"])
        base["service"] = "-"
        base["dur"]     = round(random.uniform(0.0001, 0.01), 6)

    elif attack_id == 3:  # Backdoor
        base["dur"]     = round(random.uniform(100, 3600), 2)
        base["state"]   = "CON"
        base["service"] = random.choice(["ssh", "ftp", "irc"])
        base["spkts"]   = random.randint(100, 500)
        base["dpkts"]   = random.randint(100, 500)
        base["swin"]    = 0
        base["dwin"]    = 0

    elif attack_id == 4:  # Exploits
        base["sbytes"]  = random.randint(1000, 100000)
        base["dbytes"]  = random.randint(500, 50000)
        base["tcprtt"]  = round(random.uniform(0, 0.01), 6)
        base["synack"]  = round(random.uniform(0, 0.01), 6)
        base["stcpb"]   = random.randint(0, 100)
        base["dtcpb"]   = random.randint(0, 100)
        base["state"]   = random.choice(["CON", "FIN"])

    elif attack_id == 5:  # Fuzzers
        base["proto"]   = random.choice(PROTOCOLS)
        base["spkts"]   = random.randint(1, 5)
        base["sbytes"]  = random.randint(50, 500)
        base["state"]   = random.choice(["INT", "CLO", "PAR"])
        base["service"] = "-"

    elif attack_id == 6:  # Generic
        base["proto"]   = "tcp"
        base["spkts"]   = random.randint(1, 10)
        base["dbytes"]  = 0
        base["dpkts"]   = 0
        base["state"]   = "INT"
        base["is_sm_ips_ports"] = 1

    return base


def generate(
    n_normal: int = 40000,
    n_attack: int = 10000,
    output_path: str = "data/sample_traffic.csv",
    random_seed: int = 42,
) -> pd.DataFrame:
    random.seed(random_seed)
    np.random.seed(random_seed)

    records = [_normal_traffic() for _ in range(n_normal)]

    attack_ids = [1, 2, 3, 4, 5, 6]
    per_attack = n_attack // len(attack_ids)
    for aid in attack_ids:
        records += [_attack_traffic(aid) for _ in range(per_attack)]

    df = pd.DataFrame(records).sample(frac=1, random_state=random_seed).reset_index(drop=True)
    Path(output_path).parent.mkdir(exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df):,} samples → {output_path}")
    print(f"Label distribution:\n{df['attack_cat'].value_counts()}")
    return df


if __name__ == "__main__":
    generate()
