"""CIC-IDS2018 schema 草案（E12 第一档，claims.md §5.7 / C-31）。

数据来源：CIC "Processed Traffic Data for ML Algorithms"（匿名 S3 ca-central-1，
仅下载该子目录 CSV，不下载原始 pcap）；数据存放 data/cicids2018/（gitignore，不入库）。

状态：DRAFT —— 列清单与标签映射基于 CICFlowMeter 公开口径，属预期值；
必须先经 validate_against_csv() 对真实 CSV 校验通过、并锁定 unknown_holdout
（跑数前须回写 claims §5.7 附录登记留出家族选择），才允许用于训练/划分。
"""

from utils.schema_registry import DatasetSchema, register

# 数据目录（不入库；不得与 processed_dataset 混放）
CSV_DIR = "data/cicids2018"

# CICFlowMeter 标识符/标签列（语义与 dataset_200 的 EXCLUDED_COLUMNS 同集合；
# 列名以真实 CSV 为准，validate_against_csv 校验时不匹配即失败）
# 真实 CSV（2026-12-14 下载核验）：无 Flow ID / Source IP / Destination IP /
# Source Port 标识列，首列即 Dst Port，末列为 Label；仅 Timestamp 为非数值需排除
EXCLUDED_COLUMNS = {
    "Timestamp",
    "Label",
}

# 标签映射草案：CIC-IDS2018 processed CSV 的 Label 取值（官方拼写，含 Infilteration 原始拼写错误）
# 按真实 CSV 全量标签核对（2026-12-14，10 个 CSV 联合取值）：修正 SlowHTTPTest 拼写、
# 补齐草案遗漏的 3 个 DDoS 标签。已知脏值 "Label"（Thuesday-20-02 文件 Excel
# 1048576 行截断导致的表头残留行）不进映射，由清洗脚本显式丢弃（KNOWN_GLITCH_LABELS）
RAW_LABEL_MAPPING = {
    "Benign": 0,
    "FTP-BruteForce": 1,
    "SSH-Bruteforce": 2,
    "DoS attacks-GoldenEye": 3,
    "DoS attacks-Slowloris": 4,
    "DoS attacks-SlowHTTPTest": 5,
    "DoS attacks-Hulk": 6,
    "Bot": 7,
    "Infilteration": 8,
    "Brute Force -Web": 9,
    "Brute Force -XSS": 10,
    "SQL Injection": 11,
    "DDOS attack-HOIC": 12,
    "DDOS attack-LOIC-UDP": 13,
    "DDoS attacks-LOIC-HTTP": 14,
}

# 清洗阶段显式丢弃的已知脏标签值（禁止静默丢弃其他任何取值）
KNOWN_GLITCH_LABELS = {"Label"}

# 合并后训练口径（草案）：Web 三类合并为 Web Attack 家族；合并阈值规则与 dataset_200 一致
MERGED_LABEL_MAPPING = {
    # 2026-12-17 跑数前重排（用户确认）：已知类 0..9 连续 + 留出家族 Web Attack=10（最大码，
    # 使 openset unknown_label 无冲突）。退化类给隔离码 90/91，清洗时显式剔除并登记。
    "Benign": 0,
    "Bot": 1,
    "DDoS attacks-LOIC-HTTP": 2,
    "DDOS attack-HOIC": 3,
    "DDOS attack-LOIC-UDP": 4,
    "DoS attacks-GoldenEye": 5,
    "DoS attacks-Hulk": 6,
    "DoS attacks-Slowloris": 7,
    "Infilteration": 8,
    "SSH-Bruteforce": 9,
    "Web Attack": 10,         # ← Brute Force -Web / Brute Force -XSS / SQL Injection（留出家族）
    "FTP-BruteForce": 90,           # 退化：5000 行池仅 4 个唯一 78 维向量
    "DoS attacks-SlowHTTPTest": 91,  # 退化：5000 行池仅 5 个唯一 78 维向量
}

# 退化类登记（2026-12-17 跑数前，用户确认口径）：唯一特征向量数 < TARGET_PER_CLASS(769)，
# 作为已知类不可训练。主实验剔除；重复填充消融变体另立 C-37 预注册，不得混入主 split。
DEGENERATE_CLASSES = ("FTP-BruteForce", "DoS attacks-SlowHTTPTest")
DEGENERATE_CODES = frozenset(MERGED_LABEL_MAPPING[f] for f in DEGENERATE_CLASSES)

# 文本分支：与 dataset_200 同一 20 字段口径（numeric_template 同源设定），
# 实际可保留字段以真实 CSV 列名交集为准（validate 阶段强制校验）
# 与 dataset_200 同一 20 字段语义口径；列名按真实 CSV 的 CICFlowMeter 缩写拼写
# （2026-12-14 与表头逐项核对，validate_against_csv 强制同源性）
TEXT_FEATURES = [
    "Dst Port",
    "Protocol",
    "Flow Duration",
    "Tot Fwd Pkts",
    "Tot Bwd Pkts",
    "TotLen Fwd Pkts",
    "TotLen Bwd Pkts",
    "Flow Byts/s",
    "Flow Pkts/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Fwd IAT Mean",
    "Bwd IAT Mean",
    "Pkt Size Avg",
    "Down/Up Ratio",
    "SYN Flag Cnt",
    "ACK Flag Cnt",
    "PSH Flag Cnt",
    "URG Flag Cnt",
]


# ---------------------------------------------------------------------------
# 数据形状常量（2026-12-15 按真实 CSV 表头逐字核对；清洗/划分脚本共用单一真相源）
# ---------------------------------------------------------------------------

# 规范表头（9/10 文件，共 80 列；Thuesday-20-02 多 5 个标识列见
# FILE_EXTRA_EXCLUDED_COLUMNS）。Timestamp 为非数值标识列、Label 为标签列，
# 清洗产物不含这两列 → 数值分支 78 维（validate_against_csv numeric_dim 一致）
RAW_COLUMNS = ['Dst Port', 'Protocol', 'Timestamp', 'Flow Duration', 'Tot Fwd Pkts', 'Tot Bwd Pkts', 'TotLen Fwd Pkts', 'TotLen Bwd Pkts', 'Fwd Pkt Len Max', 'Fwd Pkt Len Min', 'Fwd Pkt Len Mean', 'Fwd Pkt Len Std', 'Bwd Pkt Len Max', 'Bwd Pkt Len Min', 'Bwd Pkt Len Mean', 'Bwd Pkt Len Std', 'Flow Byts/s', 'Flow Pkts/s', 'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max', 'Flow IAT Min', 'Fwd IAT Tot', 'Fwd IAT Mean', 'Fwd IAT Std', 'Fwd IAT Max', 'Fwd IAT Min', 'Bwd IAT Tot', 'Bwd IAT Mean', 'Bwd IAT Std', 'Bwd IAT Max', 'Bwd IAT Min', 'Fwd PSH Flags', 'Bwd PSH Flags', 'Fwd URG Flags', 'Bwd URG Flags', 'Fwd Header Len', 'Bwd Header Len', 'Fwd Pkts/s', 'Bwd Pkts/s', 'Pkt Len Min', 'Pkt Len Max', 'Pkt Len Mean', 'Pkt Len Std', 'Pkt Len Var', 'FIN Flag Cnt', 'SYN Flag Cnt', 'RST Flag Cnt', 'PSH Flag Cnt', 'ACK Flag Cnt', 'URG Flag Cnt', 'CWE Flag Count', 'ECE Flag Cnt', 'Down/Up Ratio', 'Pkt Size Avg', 'Fwd Seg Size Avg', 'Bwd Seg Size Avg', 'Fwd Byts/b Avg', 'Fwd Pkts/b Avg', 'Fwd Blk Rate Avg', 'Bwd Byts/b Avg', 'Bwd Pkts/b Avg', 'Bwd Blk Rate Avg', 'Subflow Fwd Pkts', 'Subflow Fwd Byts', 'Subflow Bwd Pkts', 'Subflow Bwd Byts', 'Init Fwd Win Byts', 'Init Bwd Win Byts', 'Fwd Act Data Pkts', 'Fwd Seg Size Min', 'Active Mean', 'Active Std', 'Active Max', 'Active Min', 'Idle Mean', 'Idle Std', 'Idle Max', 'Idle Min', 'Label']

# Thuesday-20-02 文件特有额外标识列（官方发布异构，清洗时显式丢弃并计数）
FILE_EXTRA_EXCLUDED_COLUMNS = {
    "Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv": {
        "Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port",
    },
}

# 缩写列名 → dataset_200 规范名（12 处拼写差异；20 个文本字段语义一一对应）。
# 目的：清洗产物改用 dataset_200 规范名后，红线脚本 split_modality.py
# （TEXT_FEATURES / generate_text_description 均为规范名）零修改即可处理
# dataset_id=1。数值分支列集合不受改名影响（仍 78 维）。
CANONICAL_RENAME = {'Dst Port': 'Destination Port', 'Tot Fwd Pkts': 'Total Fwd Packets', 'Tot Bwd Pkts': 'Total Backward Packets', 'TotLen Fwd Pkts': 'Total Length of Fwd Packets', 'TotLen Bwd Pkts': 'Total Length of Bwd Packets', 'Flow Byts/s': 'Flow Bytes/s', 'Flow Pkts/s': 'Flow Packets/s', 'Pkt Size Avg': 'Average Packet Size', 'SYN Flag Cnt': 'SYN Flag Count', 'ACK Flag Cnt': 'ACK Flag Count', 'PSH Flag Cnt': 'PSH Flag Count', 'URG Flag Cnt': 'URG Flag Count'}

# 原始标签 → 合并家族名（清洗时经 MERGED_LABEL_MAPPING 得到训练编码；
# "Web Attack" = Brute Force -Web / Brute Force -XSS / SQL Injection 三类合并）
RAW_FAMILY = {'Benign': 'Benign', 'FTP-BruteForce': 'FTP-BruteForce', 'SSH-Bruteforce': 'SSH-Bruteforce', 'DoS attacks-GoldenEye': 'DoS attacks-GoldenEye', 'DoS attacks-Slowloris': 'DoS attacks-Slowloris', 'DoS attacks-SlowHTTPTest': 'DoS attacks-SlowHTTPTest', 'DoS attacks-Hulk': 'DoS attacks-Hulk', 'Bot': 'Bot', 'Infilteration': 'Infilteration', 'Brute Force -Web': 'Web Attack', 'Brute Force -XSS': 'Web Attack', 'SQL Injection': 'Web Attack', 'DDOS attack-HOIC': 'DDOS attack-HOIC', 'DDOS attack-LOIC-UDP': 'DDOS attack-LOIC-UDP', 'DDoS attacks-LOIC-HTTP': 'DDoS attacks-LOIC-HTTP'}

# ⚠️ 开集留出家族：跑数前必须锁定。
# 候选（与 dataset_200 的 Web Attack 留出在语义上平行）：
#   "Web Attack"（= Brute Force -Web + XSS + SQL Injection，样本量小）
#   "Bot"（独立家族，样本量中等）
# 锁定后须回写 claims.md §5.7 附录登记，然后才能通过 validate_against_csv。
# 已锁定（2026-12-14，跑数前）：Web Attack —— 详见 claims.md §5.7 附录。
# 样本量核查：Web Attack = Brute Force -Web + XSS + SQL Injection 原始行数合计，
# 由清洗脚本统计并登记 artifacts/ledger.csv（claims 附录约定，若不支持开集评估另行登记）。
UNKNOWN_HOLDOUT = "Web Attack"


def build_schema() -> DatasetSchema:
    return DatasetSchema(
        dataset_id=1,
        key="dataset_cicids2018",
        display_name="CIC-IDS2018（E12 第一档）",
        csv_dir=CSV_DIR,
        excluded_columns=set(EXCLUDED_COLUMNS),
        text_features=list(TEXT_FEATURES),
        text_format="numeric_template",
        label_mapping=dict(RAW_LABEL_MAPPING),
        merged_label_mapping=dict(MERGED_LABEL_MAPPING),
        unknown_holdout=UNKNOWN_HOLDOUT,
    )


register(build_schema())
