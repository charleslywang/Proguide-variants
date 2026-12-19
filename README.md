# Proguide-variants

中文文档：[README_zh.md](README_zh.md)

## Overview

Proguide-variants is a deep learning framework for predicting CRISPR-Cas9 sgRNA editing efficiency from DNA sequences, RNA sequences, and protein variant embeddings.

## Installation

Create and activate the environment:

```bash
conda env create -n Proguide -f environment.yml
conda activate Proguide
```

`environment.yml` contains only the packages to install. The environment name is supplied with `-n Proguide`.

The default configuration installs CPU-only PyTorch 2.9.1 from the official PyTorch CPU wheel index. For GPU use with CUDA 13.0, replace the `pip` section in `environment.yml` before creating the environment with:

```yaml
  - pip:
      - --index-url https://download.pytorch.org/whl/cu130
      - torch==2.9.1+cu130
```

Alternatively, after creating the CPU environment, install the GPU wheel with:

```bash
pip install torch==2.9.1+cu130 --index-url https://download.pytorch.org/whl/cu130
```

A compatible NVIDIA driver is required for GPU use.

## Protein Language Model Download (Optional)

The protein language model used by Proguide-variants is ESMC-600M (ESM Cambrian), which is available in GitHub - Biohub/esm: A world model of protein biology, evolutionary scale modeling for proteins: https://github.com/biohub/esm.

Follow the upstream repository to install the `esm` package and download the ESMC-600M model weights from Hugging Face: https://huggingface.co/biohub/ESMC-600M.

Then follow the upstream ESMC instructions to configure the environment, input the protein variant sequences, generate their embeddings, and save one `.npy` file per protein in the directory passed to `--prot_seq_dir`.

This step is optional if the protein embedding `.npy` files are already available. `model_train.py` and `predict.py` consume precomputed embeddings and do not call ESMC at runtime.

## Usage

### Input data

Training requires a CSV with these columns:

```text
Sample_ID, Protein, DNA_Sequence, RNA_Sequence, Efficiency
```

Prediction requires `Sample_ID`, `Protein`, `DNA_Sequence`, and `RNA_Sequence`. `Efficiency` is optional for prediction.

An example CSV is provided at `data/test.csv`. Protein embeddings must be stored as `.npy` files in the directory passed to `--prot_seq_dir`; the example commands below use `protein_input/`. The `.npy` file name must correspond to the protein name in the `Protein` column of the input CSV, using one of these two forms:

```text
<protein_name>.npy
<protein_name>_embeddings.npy
```

For example, a row with `Protein` = `WT-SpCas9` requires `WT-SpCas9.npy` or `WT-SpCas9_embeddings.npy` in `--prot_seq_dir`.

### Model training

```bash
python model/model_train.py \
  --csv data/test.csv \
  --prot_seq_dir protein_input \
  --output output/train_predictions.csv \
  --model_dir output/models
```

`data/test.csv` is a small demo file; replace it with your own dataset for real training. By default this runs 5 folds (`--n_splits 5`). Training writes a single CSV: the input table unchanged plus one final `Pre_Efficiency` column with the out-of-fold predictions. The best model `.pt` checkpoint of each fold is saved in `--model_dir`.

#### Common training arguments

| Argument | Description |
|---|---|
| `--csv` | Input training CSV. Required. |
| `--prot_seq_dir` | Directory with protein embedding `.npy` files. Required. |
| `--output` | Output CSV path. Required. |
| `--model_dir` | Directory for per-fold best model `.pt` files. Required. |
| `--n_splits` | Number of CV folds. Default `5`. |
| `--epochs` | Maximum epochs per fold. Default `40`. |
| `--early_stop_metric` | Metric used for early stopping. Default `val_r2`. |

### Model prediction

Predict with the five packaged fold checkpoints:

```bash
python model/predict.py \
  --csv data/test.csv \
  --prot_seq_dir protein_input \
  --model_dir checkpoint/best \
  --output output/predictions.csv
```

`--model_dir` is a directory of checkpoints. The script scans for `*_best_model.pt` and averages predictions across all discovered checkpoints.

#### Prediction arguments

| Argument | Description |
|---|---|
| `--csv` | Input CSV with sequence and protein columns. Required. |
| `--prot_seq_dir` | Directory with protein embedding `.npy` files. Required. |
| `--model_dir` | Directory of checkpoints. If omitted, project output folders are searched automatically. |
| `--output` | Output CSV. Default is the input stem with `_pred.csv`. |
| `--batch_size` | Batch size. Default `256`. |
| `--device` | `cuda` or `cpu`. Default depends on GPU availability. |

Prediction writes the input table unchanged plus one final `Pre_Efficiency` column.
