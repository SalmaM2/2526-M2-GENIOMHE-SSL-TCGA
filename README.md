# *AI & Deep Learning Project:*

# Self-Supervised Learning for Cancer Type Classification from TCGA data

Student: Salma Mbarki
Master 2 GENIOMHE-AI, Univ. Évry Paris-Saclay.

## Abstract

High-dimensional transcriptomic data such as bulk RNA-Seq pose major challenges for machine learning models due to their large feature space, limited labeled samples, and strong biological structure. While deep learning methods have shown promise in this domain, their performance is often constrained by the scarcity of annotated data and the difficulty of learning biologically meaningful representations directly from gene-level expression profiles.

In this project, we propose a biologically informed self-supervised learning (SSL) framework for cancer classification from RNA-Seq data. The approach relies on pathway-level representations derived from curated biological gene sets (KEGG / MSigDB) to construct a meaningful low-dimensional embedding of transcriptomic samples. An encoder is first pre-trained in a self-supervised manner to predict pathway activity profiles from raw gene expression data. The resulting encoder is then fine-tuned for supervised cancer type classification using a limited number of labeled samples from TCGA.

---

## Project Objectives
The objectives of this project are:

- Explore the structure and distribution of TCGA transcriptomic data
- Build a supervised baseline model for cancer type classification
- Learn biologically meaningful representations using self-supervised learning
- Evaluate the impact of SSL compared to baseline in terms of performance improvement
- Provide a fully reproducible and modular pipeline

---

## Dataset
- **Modality**: RNAseq data (gene expression data)
- **Samples**: 9349 tumor and normal samples
- **Features**: 19889 genes (with ENSG identifiers)
- **Labels**: Cancer types (multi-class classification)

**Raw TCGA gene expression data**  
  (`mRNA_coding.omics.parquet`, `label.parquet`)  
  → available [here](https://drive.google.com/drive/folders/15dTheuyfsoQ3sBDTzt-EadyM6XkcZbK-?usp=drive_link)

- **Pathway gene set database (KEGG / MSigDB)**  
  (`kegg2025.gmt`)  
  → available [here](https://drive.google.com/drive/folders/1r6rO3cRmiXugFeTD_fvsPCuin1l5Oy1R?usp=drive_link)

### Expected "data" directory structure
After download, place the files as follows:

```text
data/
└── raw/
    ├── mRNA_coding.omics.parquet
    ├── label.parquet
    └── kegg2025.gmt
```

---

## Pipeline Overview
1. Exploratory Data Analysis (EDA)
2. Preprocessing & dataset splitting
3. Baseline supervised training
4. Pathway-level representation
5. SSL pretraining
6. SSL fine-tuning
7. Evaluation & visualization


## Approach Diagram

```mermaid
flowchart LR

%% =========================
%% (a) SSL Pre-training
%% =========================
subgraph PRE["(a) Pre-training"]
    direction TB

    X["TCGA mRNA Expression<br/>(unlabeled samples)"]
    MAP["Gene-to-Pathway Mapping"]
    E1["Encoder"]
    P["Pretext task<br/>Pathway Activity Prediction"]
    E2["Pre-trained Encoder"]

    X --> MAP
    MAP --> E1
    E1 --> P
    P --> E2
end

%% =========================
%% (b) Supervised Fine-tuning
%% =========================
subgraph FT["(b) Supervised Fine-tuning"]
    direction TB

    XY["TCGA Labeled Samples"]
    E3["Encoder"]
    H["Classification Head"]
    M["Cancer Type Classifier"]

    XY --> E3
    E3 --> H
    H --> M
end

%% Transfer learning
E2 -.-> E3
```

---

## Repository Structure
```text
.
├── data/
│   ├── raw/
│   ├── processed/
│   └── results/
├── src/
│   ├── eda.py
│   ├── preprocess.py
│   ├── baseline.py
│   ├── pathways.py
│   ├── mapping.py
│   ├── ssl_pretrain.py
│   ├── ssl_finetune.py
│   ├── visualize_baseline.py
│   └── visualize_final.py
├── main_pipeline.ipynb
├── requirements.txt
└── README.md
```

---

## Installation

Clone the repository and set up the Python environment:
```bash
git clone --branch salma-branch https://github.com/ai4precision-medicine/2526-m2geniomhe-SSL-tcga.git
cd 2526-m2geniomhe-SSL-tcga

python -m venv venv
source venv/bin/activate  # Linux / macOS

# or
venv\Scripts\activate     # Windows

pip install -r requirements.txt
```
---

## Running the Pipeline

### 1. Exploratory Data Analysis
```bash
python src/eda.py   --expr-path data/raw/mRNA_coding.omics.parquet   --label-path data/raw/label.parquet   --out-dir data/results/eda
```
### 2. Preprocessing
This step allows to standardize all gene expression features using a global StandardScaler, and also splitting the dataset in a stratified manner into self-supervised pretraining (70%), supervised fine-tuning (15%), and test (15%) sets to preserve cancer-type class distributions across splits.

```bash
  python src/preprocess.py --expr data/raw/mRNA_coding.omics.parquet --labels data/raw/label.parquet --out data/processed --label_col cancer_type --ssl_frac 0.70 --finetune_frac 0.15 --test_frac 0.15 --seed 42
```
### 3. Supervised Baseline
The supervised baseline consists of a two-hidden-layer multilayer perceptron (MLP) with ReLU activations and dropout regularization, trained on varying proportions of the fine-tuning set and evaluated on a held-out test set to assess performance as a function of labeled data availability.
```bash
  python src/baseline.py --finetune data/processed/finetune.parquet --test data/processed/test.parquet --out data/results/baseline --epochs 30 --lr 5e-4 --batch_size 64 --dropout 0.3 --hidden1 1024 --hidden2 512 --repeats 3 --seed 42
```
### 4. Gene-to-pathway mapping
This step is implemented to convert raw gene expression columns from Ensembl gene IDs (ENSG...) to HGNC gene symbols, which is a required step prior to pathway score computation.
```bash
python src/mapping.py --expr data/processed/pretrain.parquet --pathways data/processed/pathways/pathway_scores.parquet --out data/processed/pretrain_pathways.parquet
```

### 5. Pathway Score Computation
This step computes pathway activity scores using ssGSEA.
```bash
  python src/pathways.py --expr data/processed/pretrain.parquet --gmt data/raw/kegg2025.gmt --out data/processed
```

### 6. SSL Pretraining

Two experimental settings are supported during this step:

- **Experiment A (Hybrid SSL)**  
  The encoder is pretrained using a combination of self-supervised objectives:
  (i) a **masked reconstruction loss**, encouraging recovery of masked gene expression values,
  (ii) a **contrastive representation alignment loss**, promoting consistency between gene-level and pathway-level representations, and
  (iii) a lightweight regularization term.  
  This setting combines local reconstruction with global biological structure.

- **Experiment B (Reconstruction-only SSL)**
  The encoder is pretrained using **only a masked reconstruction objective**, corresponding to a pure **Masked Autoencoder (MAE)** formulation.
  Contrastive and auxiliary losses are disabled, allowing isolation of the contribution of reconstruction-based self-supervision.

Both experiments use the same encoder architecture and training data, and differ only in the self-supervised loss formulation.

```bash
python src/ssl_pretrain.py \
  --experiment expA \
  --mapped data/processed/pretrain.parquet \
  --pathways data/processed/pretrain_pathways.parquet \
  --out data/results/ssl_pretrain/expA
```
Replace "expA" with "expB" to run Ppre-training for Experiment B.


### 7. SSL Fine-tuning
```bash
python src/ssl_finetune.py \
  --experiment expA \
  --encoder data/results/ssl_pretrain/expA/ssl_model.pth \
  --finetune data/processed/finetune.parquet \
  --test data/processed/test.parquet \
  --out data/results/ssl_finetune/expA \
  --freeze_encoder true
```
Set --freeze_encoder false to run end-to-end fine-tuning.
Replace "expA" with "expB" to run fine-tuning for Experiment B.

### 8. Visualization
```bash
python src/visualize_baseline.py
python src/visualize_final.py
```
---

## Results

*Assessment of main SSL strategy*

We first evaluate the impact of self-supervised pretraining based on pathway activity prediction, combining a masked reconstruction objective (MAE-like) and a contrastive alignment loss during SSL pretraining (Experiment A).

Performance is evaluated on downstream multi-class cancer type classification using TCGA samples, under varying proportions of labeled training data. Results are reported in terms of mean test accuracy and macro-averaged F1 score, averaged over multiple runs.

Key observations (Experiment A):

SSL-based models (both frozen and unfrozen encoder variants) consistently outperform the supervised baseline when the amount of labeled data is limited.

The performance gap is largest in the low-label regime (10–30%), demonstrating improved sample efficiency.

As the training proportion increases, baseline performance gradually catches up, and all models converge at high label availability.

Frozen and unfrozen fine-tuning strategies yield very similar performance, with no systematic advantage for full fine-tuning.

These results indicate that SSL pretraining successfully learns representations that transfer well to downstream cancer classification, especially when labeled data are scarce.

*Alternative SSL Strategy (Experiment B)*

In Experiment B, we explore an alternative SSL configuration where pretraining relies only on a reconstruction-based objective, without contrastive alignment. This experiment aims to assess whether simpler SSL objectives are sufficient to learn transferable representations from pathway-level signals.

Contrary to Experiment A, SSL models in Experiment B do not outperform the supervised baseline. In most training regimes, the baseline model achieves higher accuracy and macro F1 than both frozen and unfrozen SSL variants.

These results suggest that reconstruction-only SSL is insufficient in this setting, and that contrastive alignment plays a critical role in learning discriminative and transferable representations.

---

## Discussion
Our results confirm that self-supervised pretraining can improve phenotype prediction from gene expression data, but only under specific conditions. In particular, the benefits of self-supervised learning (SSL) are most pronounced in low-label regimes, where the number of labeled samples available for supervised training is limited. This observation is consistent with the primary motivation of SSL approaches, which aim to leverage large amounts of unlabeled data to learn transferable representations that reduce dependence on annotated samples.

In our experiments, SSL pretraining based on pathway activity prediction (Experiment A) consistently outperformed a supervised baseline model when the proportion of labeled training data was small. The largest performance gains were observed at training proportions between 10% and 30%, a setting that closely reflects realistic clinical scenarios where labeled molecular data are scarce. As the amount of labeled data increased, the performance gap between SSL-based models and the baseline progressively decreased, and the curves converged in the high-data regime. This suggests that while supervised models are capable of learning effective representations given sufficient labeled data, SSL provides a clear advantage when label availability is limited by improving sample efficiency.

The effectiveness of SSL in this context also depended on the design of the pretext task. Experiment A relied on a biologically informed pretraining objective, in which the encoder was trained to predict pathway activity profiles derived from gene expression data. This task enforces a structured representation aligned with known biological organization, thereby encouraging the model to capture meaningful functional patterns. In contrast, Experiment B, which employed a simplified SSL objective with reduced structural constraints, failed to outperform the supervised baseline. This result highlights that SSL does not systematically lead to improved performance and that the alignment between the pretext task and the underlying biological structure of the data is critical for learning transferable representations.

These findings are in line with previous studies showing that the success of self-supervised methods strongly depends on the relevance of the pretraining objective to the downstream task. When the pretext task is weakly aligned with the target domain, the induced representations may not provide additional useful information and can even become counterproductive. In our setting, the lack of improvement observed in Experiment B suggests that pathway-informed objectives play a central role in guiding representation learning for transcriptomic data.

Another important observation concerns the fine-tuning strategy. Across experiments, frozen fine-tuning provided limited or no improvement over the baseline, whereas allowing the encoder weights to be updated during fine-tuning was necessary to fully exploit the benefits of pretraining. This indicates that the representations learned during SSL pretraining are not directly optimal for downstream classification and must be adapted to the target task. Such behavior has been previously reported in SSL studies on gene expression data and reinforces the importance of unfrozen fine-tuning when transferring pretrained models.

### Limitations
Despite these encouraging results, several limitations should be acknowledged. First, the experiments were conducted on a single dataset (TCGA), and the robustness of the proposed approach to dataset heterogeneity or cross-cohort transfer was not evaluated. Second, the encoder architecture was fixed throughout the study, although representation quality is known to be architecture-dependent. Finally, only a limited set of SSL configurations was explored, and further investigation of alternative biologically grounded pretext tasks may lead to additional improvements.

## Conclusion
Overall, this work demonstrates that self-supervised pretraining can enhance downstream cancer classification from gene expression data when biologically meaningful pretext tasks are employed and when labeled data are scarce. At the same time, the results emphasize that SSL is not universally beneficial and must be carefully designed to align with the structure and constraints of the biological problem at hand.

---
