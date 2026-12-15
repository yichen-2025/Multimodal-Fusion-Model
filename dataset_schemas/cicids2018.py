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
    "Benign": 0,
    "FTP-BruteForce": 1,
    "SSH-Bruteforce": 2,
    "DoS attacks-GoldenEye": 3,
    "DoS attacks-Slowloris": 4,
    "DoS attacks-SlowHTTPTest": 5,
    "DoS attacks-Hulk": 6,
    "Bot": 7,
    "Infilteration": 8,
    "Web Attack": 9,          # ← Brute Force -Web / Brute Force -XSS / SQL Injection
    "DDOS attack-HOIC": 10,
    "DDOS attack-LOIC-UDP": 11,
    "DDoS attacks-LOIC-HTTP": 12,
}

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
