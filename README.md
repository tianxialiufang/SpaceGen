# 🧬 SpaceGen: Dynamic Chemical Space Exploration Accelerates Drug Design via Reinforcement Learning and Assembly Optimization

![模型总括图](/figures/model.png)

## 📚 Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Software Requirements](#software-requirements)
- [Installation Guide](#installation-guide)
- [Quick Start](#quick-start)
- [Data Preparation Pipeline](#data-preparation-pipeline)
- [Usage](#usage)
  - [RL-Based Molecular Generation](#rl-based-molecular-generation)
  - [Ligand Analysis Module](#ligand-analysis-module)
- [Project Structure](#project-structure)
- [Important Notes](#important-notes)
- [License](#license)

## 🚀 Overview

SpaceGen is an innovative and scalable framework for ultra-large chemical space construction and intelligent molecule generation. By integrating diverse building block sources, refining reaction rule mapping, and incorporating reinforcement learning strategies, SpaceGen addresses limitations in current virtual libraries and generative models.

The method supports compact storage (<100 MB), enables rapid retrieval, and ensures synthetic feasibility. Core innovations include:

- **BRICAP-based fragmentation** for efficient molecular reconstruction
- **TD3-guided molecular generation** using Twin Delayed DDPG algorithm
- **Hybrid virtual screening pipeline** combining ligand- and structure-based approaches
- **Multi-objective optimization** balancing docking scores with drug-like properties

Validated on multiple drug targets (CDK9, FGFR4, KIF18A), SpaceGen has successfully produced nanomolar lead compounds, demonstrating high efficiency, targetability, and practical utility in modern drug discovery.

## ✨ Key Features

- **Compressed Chemical Space**: Store billions of virtual compounds in <100MB using combinatorial assembly
- **Reaction-Guided Assembly**: Building blocks assembled via validated reaction rules for synthetic feasibility
- **Reinforcement Learning**: TD3 algorithm optimizes molecular generation for target-specific properties
- **Multi-Objective Optimization**: Balance docking scores, QED, SA score, LogP, TPSA, and molecular weight
- **Ligand-Based Design**: Fragment known ligands and search for matched building blocks
- **Interactive Web Interface**: Gradio-based UI for visual ligand analysis and fragmentation
- **Flexible Reward Predictors**: Support for docking scores (QVina), similarity, and custom metrics

## 💻 Software Requirements

This package is supported on **Linux** and **Windows**. Tested on:
- Windows 11 24H2
- Ubuntu 22.04

### Software Requirements

| Component | Version | Notes |
|-----------|---------|-------|
| Python | 3.8.18 | Defined in environment.yaml |
| PyTorch | 1.10.1+cu102 | CUDA 10.2 support for GPU acceleration |
| RDKit | 2022.9.1 | Cheminformatics toolkit |
| OpenBabel | 3.0.0 | Molecular file conversion (note: environment.yaml uses 3.0.0) |
| QVina | 0.02 | Molecular docking ([download](https://qvina.github.io/)) |

> **Note**: While README may reference OpenBabel >= 3.1.1, the provided environment.yaml uses 3.0.0.

## ⚙️ Installation Guide

```bash
# Clone the repository
git clone https://github.com/clearbob999/Spacegen.git
cd Spacegen

# Create conda environment from YAML configuration
conda env create -f environment.yaml

# Activate the environment (note: environment name is 'rl_qvina')
conda activate rl_qvina
```

## 🎯 Quick Start

### 1. Prepare Building Block Data

Download building block libraries from [Enamine](https://enamine.net/building-blocks/building-blocks-catalog) and place SDF files in `Data/1_brickdata/`:

```
Data/1_brickdata/
├── Enamine_BB.sdf        # Building blocks from Enamine catalog
├── BBstock.sdf           # Building blocks from Enamine global stock
└── MucleBB.sdf           # Building blocks from Mcule
```

### 2. Preprocess Building Blocks

```bash
cd scripts/data

# Step 1: Extract and preprocess building blocks
python brick_extract_1.py \
  --input_path ../../Data/1_brickdata/Enamine_BB.sdf \
  --fingerprint morgan \
  --rule_path ../../Data/2_rules/rules.xlsx \
  --process_dir ../../Data/1_brickdata/brick_process

# Step 2: Map building blocks to reaction rules
python bricks_to_rules_2.py \
  --input_path ../../Data/1_brickdata/Enamine_BB.sdf \
  --fingerprint morgan \
  --rule_path ../../Data/2_rules/rules.xlsx \
  --process_dir ../../Data/1_brickdata/brick_process

# Step 3 (Optional): Cluster to reduce redundancy
python bricks_cluster_3.py \
  --process_dir ../../Data/1_brickdata/brick_process \
  --cluster_dir ../../Data/1_brickdata/brick_cluster \
  --num_picks 1000

# Step 4 (Optional): Generate chemical space
python reaction_multiprocess_4.py \
  --rule_path ../../Data/2_rules/rules.xlsx \
  --cluster_dir ../../Data/1_brickdata/brick_cluster \
  --output ../../Data/3_output/chem_space \
  --format csv
```

### 3. Run RL Training

```bash
python main.py \
  --match_brick_npy data/{target}_matched_bbs_emb_256.npy \
  --match_brick_txt data/{target}_matched_bbs.txt \
  --match_rules data/{target}_rxn_filter.txt \
  --receptor_file data/{target}.pdbqt \
  --rule_json_path data/{target}_data_for_reaction_filtered.json.gz
```

## 📖 Usage

### RL-Based Molecular Generation

The main RL module (`main.py`) generates target-specific candidate molecules guided by reward functions such as docking scores, molecular similarity, and synthetic accessibility.

#### Basic Command

```bash
python main.py \
  --match_brick_npy data/{target}_matched_bbs_emb_256.npy \
  --match_brick_txt data/{target}_matched_bbs.txt \
  --match_rules data/{target}_rxn_filter.txt \
  --receptor_file data/{target}.pdbqt \
  --rule_json_path data/{target}_data_for_reaction_filtered.json.gz
```

#### Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--max_episodes` | 5 | Number of training episodes |
| `--max_action` | 2 | Maximum steps to generate each molecule |
| `--predictor` | vina | Reward predictor type (vina, etc.) |
| `--batch_size` | 128 | Training batch size |

#### Multi-Objective Optimization

Enable multi-objective optimization to balance multiple molecular properties:

```bash
python main.py \
  --match_brick_npy data/CDK9_matched_bbs_emb_256.npy \
  --match_brick_txt data/CDK9_matched_bbs.txt \
  --match_rules data/CDK9_rxn_filter.txt \
  --receptor_file data/CDK9.pdbqt \
  --rule_json_path data/CDK9_data_for_reaction_filtered.json.gz \
  --multi_objective \
  --weight_docking 0.4 \
  --weight_qed 0.2 \
  --weight_sa 0.15 \
  --weight_logp 0.1 \
  --weight_tpsa 0.1 \
  --weight_mw 0.05
```

**Objective weights** (must sum to 1.0):
- `--weight_docking`: Docking score (default: 0.4)
- `--weight_qed`: QED drug-likeness (default: 0.2)
- `--weight_sa`: Synthetic accessibility (default: 0.15)
- `--weight_logp`: Lipophilicity (default: 0.1)
- `--weight_tpsa`: Topological polar surface area (default: 0.1)
- `--weight_mw`: Molecular weight (default: 0.05)

### Ligand Analysis Module

The Ligand Module enables fragmentation of known ligands and searches for matched building blocks from your library. This is useful for lead optimization and scaffold hopping.

#### Option 1: Command-Line Interface

```bash
# Simple ligand fragmentation
python break_ligand_5.py \
  --input "CC(OC)=C(C2=C(Cl)C=NC(NC3=NN(C)C(=O)NC3=O)C2)=C1C(=O)NC(=O)N1" \
  --BB_data "Enamine BB Catalog" \
  --minFragmentSize 4 \
  --cut_num 3 \
  --threshold 0.2
```

**Parameters**:
- `--input`: SMILES string of input ligand
- `--BB_data`: Building block library name
- `--minFragmentSize`: Minimum fragment size (default: 4)
- `--cut_num`: Number of cuts to make (default: 3)
- `--threshold`: Similarity threshold for matching (default: 0.2)

#### Option 2: Advanced Pipeline

```bash
# Advanced ligand processing with fingerprint generation
python inhibitor_data2.py \
  -BB_data "Enamine BB Catalog" \
  -minFragmentSize 4 \
  -cut_num 2 \
  -threshold 0.6 \
  -fingerprint Morgan \
  --feature 256
```

#### Option 3: Interactive Web Interface

Launch the Gradio web interface for visual ligand analysis:

```bash
python gradio_test.py
```

![Gradio界面](/figures/gradio_interface.png)

## 📁 Project Structure

```
Spacegen/
├── Data/
│   ├── 1_brickdata/           # Building block libraries (SDF)
│   ├── 2_rules/               # Reaction rules (Excel)
│   ├── 3_output/              # Generated chemical spaces
│   ├── 4_pdbdata/             # Protein structures (PDBQT)
│   └── 5_data/                # Processed data and embeddings
│
├── scripts/data/              # Core implementation
│   ├── main.py                # RL training entry point
│   ├── td3.py                 # TD3 algorithm implementation
│   ├── env.py                 # Molecular synthesis environment
│   ├── dock.py                # Docking integration with QVina
│   ├── model.py               # Neural network architectures
│   ├── model_interface.py     # Model management interface (1815 lines)
│   ├── model_interface2.py    # Extended model interface
│   ├── utils.py               # Utility functions
│   │
│   ├── brick_extract_1.py     # Building block extraction (731 lines)
│   ├── bricks_to_rules_2.py   # Rule mapping
│   ├── bricks_cluster_3.py    # Clustering for redundancy reduction
│   ├── reaction_multiprocess_4.py  # Chemical space generation (317 lines)
│   ├── break_ligand_5.py      # Ligand fragmentation CLI (415 lines)
│   ├── inhibitor_data2.py     # Advanced ligand processing
│   └── gradio_test.py         # Interactive web interface
│
├── environment.yaml           # Conda environment configuration
├── CLAUDE.md                  # Claude Code project instructions
└── README.md                  # This file
```

## ⚠️ Important Notes

### Environment Configuration
- **Environment name**: Use `conda activate rl_qvina` (not `Spacegen`)
- **Python version**: 3.8.18 (as specified in environment.yaml)
- **PyTorch version**: 1.10.1+cu102 with CUDA 10.2 support
- **OpenBabel version**: 3.0.0 in environment.yaml (documentation may reference >= 3.1.1)

### Data Requirements
- **Building blocks**: Must be requested from [Enamine](https://enamine.net/building-blocks/building-blocks-catalog)
- **Protein structures**: Prepare PDBQT files for your target proteins
- **Reaction rules**: Provided in `Data/2_rules/rules.xlsx`

### Code Statistics
- **Total lines**: ~7,595 lines of Python code across 29 files
- **Test suite**: Not yet implemented

### Multi-Target Support
The system supports different protein targets through modular design with target-specific data in directories like:
- `CDK9/`
- `FGFR4/`
- `KIF18A/`

## 📄 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- **QVina**: Molecular docking software
- **RDKit**: Open-source cheminformatics toolkit
- **Enamine**: Building block libraries
- **PyTorch**: Deep learning framework

---

**For questions or issues**, please open an issue on GitHub or contact the maintainers.
