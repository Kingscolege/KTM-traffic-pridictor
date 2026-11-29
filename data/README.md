# Dataset Provenance & Data Dictionary

## 1. Data Sources & Metadata

| Field | Details |
| :--- | :--- |
| **Origin Organization** | Department of Roads (DoR), Ministry of Physical Infrastructure & Transport (MoPIT), Nepal |
| **Data Collection Source** | Official Annual Road Traffic Census & Survey Reports (Kathmandu Valley Network) |
| **Download / Access Date** | November 2026 |
| **Licence** | Government Open Data / Public Sector Information (Nepal) — Research & Educational Use |
| **Coverage Period** | Fiscal Years 2011/12 through 2024/25 (10 Survey Cycles across 21 Monitoring Stations) |

---

## 2. File Verification & Cryptographic Hashes (MD5)

| File Path | Description | Records | Size | MD5 Checksum |
| :--- | :--- | :---: | :---: | :--- |
| `data/raw/dor_traffic_demand.csv` | Annual traffic census observations by station and year | 210 | ~65 KB | `288871bd6a4ecb76bfe0f7ddac58f8f9` |
| `data/raw/dor_traffic_stops.csv` | Station metadata, corridor routes, hourly capacity limits | 21 | ~2.1 KB | `cd84683eab8732c705ae8c70d96675f9` |

---

## 3. Directory Structure

```text
data/
├── README.md               # Source, licence, download date, MD5 checksums (this file)
├── raw/                    # Untouched, original survey records
│   ├── dor_traffic_demand.csv
│   └── dor_traffic_stops.csv
└── processed/              # Cleaned datasets, chronological splits, and forecast tables
    ├── train.csv           # Chronological training split (pre-2021, 147 rows)
    ├── test.csv            # Chronological validation split (2021–2022, 42 rows)
    └── forecast.csv        # Multi-year station forecasts through FY 2027/28
```
