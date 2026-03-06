# Dataset Setup

## Source

Dataset: [Credit Score Classification — Kaggle](https://www.kaggle.com/datasets/parisrohan/credit-score-classification)

## Download via Kaggle API

1. Install the Kaggle CLI:
   ```bash
   pip install kaggle
   ```

2. Place your `kaggle.json` API token in `~/.kaggle/`:
   ```bash
   mkdir ~/.kaggle
   cp kaggle.json ~/.kaggle/
   chmod 600 ~/.kaggle/kaggle.json
   ```

3. Download the dataset:
   ```bash
   kaggle datasets download -d parisrohan/credit-score-classification
   unzip credit-score-classification.zip -d data/
   ```

4. The notebook expects the CSV at: `data/train.csv`

## Dataset Overview

| Property | Value |
|---|---|
| Raw rows | ~100,000 |
| Rows after cleaning | ~92,761 |
| Columns (raw) | 28 |
| Columns (final) | 21 |
| Unique customers | 12,500 |
| Records per customer | 8 (monthly) |
| Target classes | Poor / Standard / Good |

> ⚠️ The raw CSV is **not committed** to this repository per Kaggle's terms of service.
