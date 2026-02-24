# STuring

This document provides a complete overview of the **STuring** — an end-to-end pipeline for training, evaluating, and interpreting multimodal models using the **Qwen2.5-Omni-7B** backbone and hierarchical learning modules (ODL + FL).

---

We have released our full dataset, click **[here](https://drive.google.com/file/d/1sGpgUK6Uh7OINtUftUZ1F30Dbf9SD0JT/view?usp=drive_link)** for access.

## 📚 Content Overview

- [STuring](#sturing)
  - [📚 Content Overview](#-content-overview)
  - [1. 📦 Parameter Configuration](#1--parameter-configuration)
    - [1.1 Dataset and Path Configuration](#11-dataset-and-path-configuration)
    - [1.2 Hidden State Extraction](#12-hidden-state-extraction)
    - [1.3 Data Splitting and Regularization](#13-data-splitting-and-regularization)
    - [1.4 Ordinal Discretization Layer (ODL)](#14-ordinal-discretization-layer-odl)
    - [1.5 Final Linear Layer (FL)](#15-final-linear-layer-fl)
  - [2. 🚀 Quick Start](#2--quick-start)
    - [2.1 Environment Setup](#21-environment-setup)
    - [2.2 Model Preparation — Qwen2.5-Omni-7B](#22-model-preparation--qwen25-omni-7b)
      - [Download via Hugging Face](#download-via-hugging-face)
      - [Download via ModelScope](#download-via-modelscope)
    - [2.3 Data Preparation](#23-data-preparation)
    - [2.4 Run Full Pipeline](#24-run-full-pipeline)
  - [3. 🧩 Code Functionalities](#3--code-functionalities)
    - [3.1 `dataset_preprocess.py`](#31-dataset_preprocesspy)
    - [3.2 `get_hiddens.py`](#32-get_hiddenspy)
    - [3.3 `train_ODL.py`](#33-train_odlpy)
    - [3.4 `train_FL.py`](#34-train_flpy)
    - [3.5 `hidden_based.py`](#35-hidden_basedpy)

## 1. 📦 Parameter Configuration

All parameters are defined in\
`/STuring/Scripts/utils/parameters.yaml`.

These parameters govern dataset paths, hidden state extraction, model training, and evaluation configurations.

### 1.1 Dataset and Path Configuration

| Parameter       | Description                                 | Example                    |
| --------------- | ------------------------------------------- | -------------------------- |
| **`dataset`**   | Dataset identifier (e.g., `"Conversation"`) | `"Conversation"`           |
| **`base_path`** | Root directory of STuring                   | `"/YourLocalPath/STuring"` |

### 1.2 Hidden State Extraction

| Parameter           | Description                                                                          | Default/Note                                |
| ------------------- | ------------------------------------------------------------------------------------ | ------------------------------------------- |
| **`extract_batch`** | Batch size for extracting hidden states                                              | Larger batch sizes require more GPU memory. |
| **`random_sample`** | Enable stochastic sampling during generation                                         | `false` (recommended)                       |
| **`prompt`**        | Type of input prompt (`understanding`, `transcribe`, `classify`)                     | `"understanding"`                           |
| **`hidden_type`**   | Type of hidden used for training ODL (`first_hidden`, `last_hidden`, `fuzed_hidden`) | `"last_hidden"`                             |
| **`device`**        | CUDA device ID                                                                       | `"0"`                                       |

`last_hidden` for last token hidden state of the last time step, last decoder layer;
`first_hidden` for mean pooling of hidden states of thhe first time step, first decoder layer;
`fuzed_hidden` for attention pooling of the above two hidden states.

💡 **Approximate GPU Memory Usage (Qwen2.5-Omni-7B)**

| Batch Size | Approx. GPU Memory |
| ---------- | ------------------ |
| `1`        | \~24 GiB           |
| `2`        | \~29 GiB           |
| `3`        | \~34 GiB           |
| `4`        | \~39 GiB           |

### 1.3 Data Splitting and Regularization

| Parameter     | Description                            | Example |
| ------------- | -------------------------------------- | ------- |
| **`seed`**    | Random seed for reproducibility        | `39`    |
| **`scale`**   | Initial scaling parameter for ODL      | `4.0`   |
| **`dropout`** | Dropout ratio for model regularization | `0.1`   |

### 1.4 Ordinal Discretization Layer (ODL)

| Parameter            | Description             | Example  |
| -------------------- | ----------------------- | -------- |
| **`odl_batch_size`** | Training batch size     | `64`     |
| **`odl_epochs`**     | Maximum training epochs | `2000`   |
| **`odl_lr`**         | Learning rate           | `0.0001` |

### 1.5 Final Linear Layer (FL)

| Parameter           | Description                              | Example    |
| ------------------- | ---------------------------------------- | ---------- |
| **`fl_batch_size`** | Training batch size                      | `128`      |
| **`fl_epochs`**     | Maximum training epochs                  | `200`      |
| **`fl_lr`**         | Learning rate                            | `0.001`    |
| **`fl_input_type`** | Input type for FL (`logits` or `scores`) | `"logits"` |

---

## 2. 🚀 Quick Start

### 2.1 Environment Setup

```bash
cd STuring
conda create -n STuring python==3.10
conda activate STuring
pip install -r requirements.txt
```

### 2.2 Model Preparation — Qwen2.5-Omni-7B

Before starting experiments, you **must download the model weights** of **Qwen2.5-Omni-7B**.\
Two approaches are supported:

#### Download via Hugging Face

```bash
from transformers import AutoProcessor, AutoModel

processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-Omni-7B")
model = AutoModel.from_pretrained("Qwen/Qwen2.5-Omni-7B")
```

#### Download via ModelScope

```bash
pip install modelscope
modelscope download --model Qwen/Qwen2.5-Omni-7B
```

Ensure the model folder structure is as follows:

```
/STuring/models/Qwen2.5_omni/
    ├── config.json
    ├── tokenizer.json
    ├── model.safetensors
    └── other files...
```

### 2.3 Data Preparation

Before running the pipeline, manually organize **.wav** files into following directory:

```
/STuring/Data/audio/train/...
/STuring/Data/audio/test/...
```

Then update your own working path in:

```
/STuring/Scripts/utils/parameters.yaml
```

### 2.4 Run Full Pipeline

After configuration, start the full pipeline:

```bash
cd /STuring/Scripts
chmod +x pipeline.sh
./pipeline.sh /YourLocalPath/STuring
```

This executes all major stages:

1. Dataset preprocessing
2. Hidden-state extraction (Qwen2.5-Omni)
3. ODL training
4. FL training
5. Evaluation

Outputs will be saved under:

```
/STuring/Data/json/{seed}/
/STuring/Data/hidden_states/{prompt}_{hidden_type}_sample{random_sample}/{seed}/
/STuring/Data/concept_scores/{seed}/
/STuring/CKPT/{ODL_checkpoints, FL_checkpoints}/
```

---

## 3. 🧩 Code Functionalities

Each script in `/STuring/Scripts` handles one component of the complete training pipeline.

---

### 3.1 `dataset_preprocess.py`

**Purpose**

- Parses and converts dataset JSONs into standardized JSONL format.
- Extracts fine-grained concept scores and splits training data into train/val sets.

**Core Functions**

- `process_train_file()` → Extracts concept scores & binary labels.
- `process_test_file()` → Prepares test set JSONL from metadata.
- `split_and_save()` → Splits data into train/validation JSONLs & score subsets.

**Run Command**

```bash
python dataset_preprocess.py
```

**Outputs**

- `/Data/json/{seed}/train_split.jsonl`
- `/Data/json/{seed}/validation_split.jsonl`
- `/Data/concept_scores/{seed}/train_concept_scores.npy`

---

### 3.2 `get_hiddens.py`

**Purpose**

- Extracts **hidden states** from Qwen2.5-Omni given audio + textual prompts.
- Supports first, last, or fused hidden representations.

**Details**

- Uses HuggingFace’s `Qwen2_5OmniForConditionalGeneration` and `Qwen2_5OmniProcessor`.
- Hidden states saved as `.npy` arrays for later ODL training.

**Run Command**

```bash
python get_hiddens.py
```

**Outputs**

```
/Data/hidden_states/{prompt}_{hidden_type}_sample{random_sample}/{seed}/
    ├── train_first_mean.npy
    ├── train_last_hidden.npy
    ├── validation_first_mean.npy
    ├── validation_last_hidden.npy
    ├── test_first_mean.npy
    └── test_last_hidden.npy
```

---

### 3.3 `train_ODL.py`

**Purpose**\
Trains the **Ordinal Discretization Layer (ODL)** — a lightweight layer that learns to map model hidden states into interpretable ordinal scores.

**Details**

- Supports different hidden types (`first`, `last`, or `fuzed`).
- Uses ordinal regression loss to align concept-level outputs.

**Run Command**

```bash
python train_ODL.py
```

**Outputs**

```
/CKPT/ODL_checkpoints/{prompt}_{hidden_type}_sample{random_sample}/{seed}/s{scale}_b{batch}_l{lr}_d{dropout}/best.pt
```

---

### 3.4 `train_FL.py`

**Purpose**\
Trains the **Final Linear Layer (FL)** that classifies samples (e.g., human vs machine) based on ODL outputs.

**Pipeline Steps**

1. Load hidden states & trained ODL checkpoints
2. Pass hidden states through ODL to generate feature vectors/logits
3. Normalize and train a linear classifier (Lightning module)

**Run Command**

```bash
python train_FL.py
```

**Outputs**

```
/CKPT/FL_checkpoints/{prompt}_{hidden_type}_sample{random_sample}/{seed}/{ODL_config}/
    ├── W_dense.pt
    ├── train_mean
    ├── train_std
```

---

### 3.5 `hidden_based.py`

**Purpose**\
Performs **evaluation** using trained ODL and FL layers.

**Details**

- Loads hidden states, concept scores, and labels.
- Computes multiple metrics:
  - ODL exact/group/nearby accuracy
  - FL validation/test accuracy
- Reports all results to console.

**Run Command**

```bash
python hidden_based.py
```
