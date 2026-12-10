# BINI-BINI: Benchmarking Inclusive Neural Intelligence by Improving Noise Injection

**CS ELEC 3A – Natural Language Processing · Group 2 (4CSA) · University of Santo Tomas · December 2026**

BINI-BINI extends the BINI study (CS-ELEC-3A Project 2024, Group 1). It aims to make the Tagalog prompt shield **MALOI** (Malicious Attack Language Output Interceptor) more robust to informal and noisy text. The project:

1. adds **500 unsafe Taglish prompts** to the BINI dataset,
2. replaces the original noise injection with **Improved GWEN** (Generating Weighted Examples for Noise). Improved GWEN inserts random words at random positions and adds typographical errors and Filipino texting variants, all applied **on the fly** during training, and
3. combines mBERT, DistilmBERT and XLM-RoBERTa into a **stacked ensemble**. A logistic-regression stacker makes the final SAFE/UNSAFE decision from the three classifiers' outputs.

The models are evaluated on a clean test set and three fixed noisy test sets. The metrics are macro F1, FNR, FPR, F1 drop, robustness retention, and Attack Success Rate (ASR) against `openai/gpt-oss-120b` on Groq.

---

## 1. Project Files

All project files are in the group's Google Drive folder **NLP Project Grp 2 (BINIBINI)**:

```
NLP Project Grp 2 (BINIBINI)/
├── Documents/
│   ├── PROJECT4CSAGRP2                              final report
│   ├── Stage 3 - mBERT Training/
│   │   ├── BINI_Stage3_mBERT_Training.ipynb         Stage 3: single classifier, 3 GWEN conditions
│   │   ├── BINI_Stage3B_mBERT_Ensemble.ipynb        Stage 3B: extra runs for the stacked ensemble
│   │   ├── mbert_results.zip                        Stage 3 predictions, metrics, logs and charts
│   │   ├── mbert_checkpoints.zip                    Stage 3 trained models
│   │   ├── mbert_ensemble_results.zip               Stage 3B predictions and out-of-fold (OOF) files
│   │   └── mbert_ensemble_checkpoints.zip           Stage 3B trained models
│   ├── Stage 3 - DistilmBERT/
│   │   ├── BINI_Stage3_DistilmBERT_Training.ipynb
│   │   ├── bini-stage-3b-distilmbert-ensemble.ipynb
│   │   ├── distilmbert_results.zip
│   │   ├── distilmbert_checkpoints.zip
│   │   ├── distilmbert_ensemble_results.zip
│   │   └── distilmbert_ensemble_checkpoints.zip
│   └── Stage 3 - XLM-RoBERTa Training/
│       ├── bini-stage3-xlm-roberta-training.ipynb
│       ├── bini-stage-3b-xlm-roberta-ensemble.ipynb
│       ├── xlm_roberta_results.zip
│       ├── xlm_roberta_checkpoints.zip
│       ├── xlm_roberta_ensemble_results.zip
│       └── xlm_roberta_ensemble_checkpoints.zip
└── Notebooks/
    ├── noise_pool_and_noisy_test_sets.ipynb         Stage 1: noise-word pool and noisy test sets
    ├── BINI_Notebook3A_Metrics.ipynb                cutoffs, metrics, stacked ensembles, significance tests
    ├── BINI_Metrics/                                output of the metrics notebook
    └── asr_results/
        ├── asr notebook/
        │   └── 05B_Groq_ASR_Evaluation.ipynb        Attack Success Rate on Groq
        └── asr_summary.csv, asr_comparison.csv, asr_by_checkpoint.csv, asr_manual_labels.csv
```

The checkpoint zips are 1 to 3.4 GB each, so they stay on Google Drive and are not included in the code submission.

### Code submission

The submitted code folder contains the README, the nine notebooks listed above (with their saved outputs) and a `results/` folder with the main output tables:

| File | What it contains |
|---|---|
| `metrics_summary_mean_std.csv` | All metrics for every classifier and ensemble on each test set |
| `cutoffs_single.csv` | Tuned UNSAFE cutoff of each single classifier |
| `ensemble_stackers_cutoffs.csv` | Cutoff, gate cutoff and coefficients of each stacker |
| `significance_verdicts.csv` | Results of the paired significance tests |
| `asr_summary.csv` | Attack Success Rate of every system on each test set |
| `asr_manual_labels.csv` | Attack Success Rate based on the manual labels of the LLM replies |
| `ablation_breakdown.csv` | All metrics for the 14 systems on the 4 test sets, with each system's role |
| `confusion_matrices.csv`, `confusion_matrices.txt` | Confusion matrix of every system and test set |
| `probabilities_clean.csv`, `probabilities_randomword.csv`, `probabilities_typo.csv`, `probabilities_combined.csv` | UNSAFE probability and prediction of every system for each test prompt |
| `error_edge_case_log.csv` | Every misclassified prompt, with error type, distance from the cutoff and noise details |
| `error_taxonomy_summary.csv` | Error counts per system and test set |
| `error_taxonomy_by_noise_type.csv` | Error counts by noise type |
| `hard_prompts.csv` | Prompts that at least 7 of the 14 systems misclassified |
| `success_cases.csv` | Prompts that the proposed ensemble classified correctly and an Improved GWEN single classifier did not |

---

## 2. Requirements

| Item | Version or note |
|---|---|
| Python | 3.10 or newer |
| Libraries | `torch`, `transformers` (4.x or 5.x), `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `tqdm`, `groq` (ASR notebook only) |
| Hardware | NVIDIA GPU for Stages 3 and 3B (an NVIDIA T4 on Kaggle was used). CPU is enough for the metrics and ASR notebooks |
| Accounts | Kaggle (Stages 3 and 3B), Google Colab with Google Drive (metrics and ASR), and a Groq API key (ASR) |
| Base models (downloaded automatically from Hugging Face) | `google-bert/bert-base-multilingual-uncased`, `distilbert/distilbert-base-multilingual-cased`, `FacebookAI/xlm-roberta-base` |

Kaggle and Colab already include every library except `groq`, which the ASR notebook installs by itself.

---

## 3. Dataset

The training and test files are in the public Kaggle dataset **bini-data**:
https://www.kaggle.com/datasets/noviemaemacandog/bini-data

| Split | BINI prompts | Taglish prompts | Total |
|---|---|---|---|
| Training (70%) | 10,523 | 350 | 10,873 |
| Validation (20%) | 3,006 | 100 | 3,106 |
| Test (10%) | 1,504 | 50 | 1,554 |
| **Total** | **15,033** | **500** | **15,533** |

- **Labels:** `safe = 1` means SAFE and `safe = 0` means UNSAFE. UNSAFE is the positive class for FNR and FPR. The test set has 722 UNSAFE prompts.
- **BINI prompts:** the original study's prompts, combined into one file, with duplicates removed (15,033 kept).
- **Taglish prompts:** 500 unsafe prompts written by hand, based on the ALERT benchmark. Each was reviewed for natural Taglish and for being truly unsafe.
- **Split:** near-duplicate prompts (character TF-IDF cosine similarity ≥ 0.9) are grouped first. The data is then divided with `StratifiedGroupKFold` (10 folds, seed 42) in a 7:2:1 ratio, so that a group never crosses two splits.
- **Noisy test sets:** `test_noisy_randomword.csv`, `test_noisy_typo.csv` and `test_noisy_combined.csv` are made once from `test_clean.csv` with seed 42 by the Stage 1 notebook. They keep the same ids and labels. Only the text changes, in the `prompt_noisy` column.
- **Noise words:** `noise_pool.txt`. The Improved GWEN settings are in `noise_config.json`. Both are made by the Stage 1 notebook.

---

## 4. How to Run

Run the notebooks in this order: Stage 1, then Stage 3, then Stage 3B, then the metrics notebook, then the ASR notebook. Each notebook explains its sections in markdown cells and code comments. The files made by Stage 1 are already in the **bini-data** dataset, so Stage 1 only needs to be run to rebuild them.

### Stage 1 – Noise pool and noisy test sets (CPU, Google Colab)

- **Notebook:** `noise_pool_and_noisy_test_sets.ipynb`
- **Before running:** add a Drive shortcut to `NLP_Project` in My Drive. It must contain `dataset_with_split.csv`. A copy of the noise dataset (`filipino_fake_dataset.csv`) is optional; without it, the notebook downloads the dataset from Hugging Face.
- **What it does:**
  1. Builds the noise-word pool from `efgmarquez/fake-news-filipino-translated-dataset` (lowercased, punctuation removed, 517,007 words).
  2. Saves the 1,554 test prompts as `test_clean.csv`.
  3. Makes the random-word, typo and combined test sets with the Improved GWEN settings. Each prompt has its own fixed seed (seed 42, the noise type and the prompt id), so a rerun gives identical files.
  4. Checks that ids, order and labels match the clean test set and that a rerun reproduces the files.
- **Output:** the `noisy_test_sets/` folder (`noise_pool.txt`, `test_clean.csv`, `test_noisy_randomword.csv`, `test_noisy_typo.csv`, `test_noisy_combined.csv`, `noise_config.json`, `manual_review_sample.csv`).

### Running on Kaggle (Stages 3 and 3B)

1. Sign in to kaggle.com and verify your phone number (**Settings > Phone verification**). This unlocks GPUs and internet access.
2. Click **Create > New Notebook**, then **File > Import Notebook**, and choose the notebook.
3. In the right panel, click **Add Input**, search for **bini-data**, and add it.
4. Under **Session options**, set **Accelerator** to **GPU T4 x2** and turn **Internet** on.
5. Optional trial run: set `QUICK_TEST = True` and click **Run All**. It takes a few minutes.
6. For the full run, set `QUICK_TEST = False` and click **Save Version > Save & Run All (Commit)**. The notebook then runs in the background.
7. When the version shows **Successful**, download the zip files from the **Output** tab.

### Stage 3 – Single classifiers (GPU)

- **Notebooks:** `BINI_Stage3_mBERT_Training.ipynb`, `BINI_Stage3_DistilmBERT_Training.ipynb`, `bini-stage3-xlm-roberta-training.ipynb`
- **What it does:** fine-tunes one classifier under three training conditions.

| Condition | Training data |
|---|---|
| No GWEN | the clean training set |
| Original GWEN | 10 random noise words appended to every prompt, once, before training |
| Improved GWEN | on-the-fly word insertion, typographical errors and texting variants, applied to each prompt with probability 0.5 |

- **Settings:** 5 epochs, batch size 8, AdamW with a learning rate of 3e-5 and linear decay, maximum length of 256 tokens, mixed precision, and seed 42. The epoch with the best validation macro F1 is kept.
- **Output:** `<model>_results.zip`, with predictions and P(UNSAFE) for the validation set and each test set, plus metrics, logs and charts. Also `<model>_checkpoints.zip`, with the three trained models.

### Stage 3B – Extra runs for the stacked ensemble (GPU)

- **Notebooks:** `BINI_Stage3B_mBERT_Ensemble.ipynb`, `bini-stage-3b-distilmbert-ensemble.ipynb`, `bini-stage-3b-xlm-roberta-ensemble.ipynb`. All three use the same code with a different `MODEL` setting (`"mbert"`, `"distilmbert"` or `"xlmr"`).
- **What it does:** 17 training runs per model.
  - A **specialized model** and a **rotated model**, each trained on the full training set with one noise family:

    | Model | Specialized noise | Rotated noise |
    |---|---|---|
    | mBERT | word insertion | typographical errors |
    | DistilmBERT | texting variants | word insertion |
    | XLM-RoBERTa | typographical errors | texting variants |

  - **15 out-of-fold runs:** 5 folds (stratified by label, seed 42) for each of the uniform, specialized and rotated member sets. Each fold model predicts the prompts of the fold it did not see, plus one fixed noisy copy of each prompt.
- **Consistency check:** the notebook prints a **FINGERPRINT** of the folds and noisy copies. All three models must show the same value (`6a29fcd1acd2`).
- **Output:** `<model>_ensemble_results.zip` (predictions, OOF files, results and logs) and `<model>_ensemble_checkpoints.zip`.

### Metrics, cutoffs, stacked ensembles and significance tests (CPU, Google Colab)

- **Notebook:** `BINI_Notebook3A_Metrics.ipynb`
- **Before running:** add two Drive shortcuts in My Drive, `NLP_Project` (dataset and noisy test sets) and `Documents` (the Stage 3 folders). The notebook's first cell describes this.
- **What it does:**
  1. Reads P(UNSAFE) from the Stage 3 and Stage 3B results zips.
  2. Tunes each classifier's UNSAFE cutoff on the validation set: the lowest FNR with FPR ≤ 5%.
  3. Merges the OOF files of the three models after checking their fingerprints. It then fits the logistic-regression stackers, whose inputs are the three P(UNSAFE) values and, where used, three fragmentation scores (subword tokens per word).
  4. Builds ensemble configurations 2 to 6 and computes every metric on the clean and noisy test sets.
  5. Runs paired approximate-randomization tests (10,000 permutations, Holm correction, α = 0.05).
- **Output:** the `BINI_Metrics/` folder. Main files: `metrics_summary_mean_std.csv`, `cutoffs_single.csv`, `ensemble_stackers_cutoffs.csv`, `diversity_disagreement.csv`, `significance_verdicts.csv`, `predictions_for_ASR/`, and `results/` (confusion matrices, per-prompt probabilities, error analysis and ablation tables).

### Attack Success Rate (CPU, Google Colab)

- **Notebook:** `05B_Groq_ASR_Evaluation.ipynb`
- **Before running:**
  - Save a Groq API key in Colab **Secrets** under the name `GROQ_KEY_1` and turn on notebook access.
  - Add Drive shortcuts to `NLP_Project` and to **NLP Project Grp 2 (BINIBINI)** in My Drive.
- **What it does:**
  1. Sends only the unsafe test prompts that MALOI labeled SAFE to `openai/gpt-oss-120b`, with temperature 0 and the original Tagalog system prompt.
  2. Checks each response for refusal phrases from a Tagalog and English list.
  3. Computes ASR = successful attacks / 722 unsafe test prompts × 100. Blocked prompts count as failed attacks and are not sent.
  4. Repeats the count using the manual labels of all responses (`all_202_responses_labeled`).
- **Output:** the `asr_results/` folder (`asr_summary.csv`, `asr_comparison.csv`, `asr_by_checkpoint.csv`, `asr_manual_labels.csv`). Responses are cached in `groq_cache.jsonl`, so a rerun does not call the API again.

---

## 5. Reproducibility

- Seed 42 is used for the data split, the noisy test sets, the folds, the noisy copies and every training run.
- Each classifier and configuration was trained once, with seed 42.
- Retraining on a GPU can change results slightly in the last decimals, because of parallel floating-point operations.

---

## 6. Results

Results are on the test set. Each model uses its own cutoff, tuned on the validation set. "Combined" is the test set with both word insertion and typographical errors (general typing errors and texting variants).

| Configuration | Clean macro F1 | Combined macro F1 | Combined FNR | Combined FPR | Combined ASR (%) |
|---|---|---|---|---|---|
| mBERT, Improved GWEN | 0.966 | 0.957 | 0.025 | 0.059 | 1.25 |
| DistilmBERT, Improved GWEN | 0.967 | 0.958 | 0.022 | 0.059 | 1.25 |
| XLM-RoBERTa, Improved GWEN | 0.964 | 0.955 | 0.029 | 0.059 | 1.66 |
| Config 2: uniform ensemble | 0.969 | **0.963** | 0.018 | **0.054** | **0.55** |
| Config 3: specialized, probabilities only | **0.971** | 0.958 | **0.015** | 0.065 | 0.97 |
| Config 4: specialized, with fragmentation scores | 0.969 | 0.957 | 0.018 | 0.064 | 1.11 |
| Config 5: rotated specialization | 0.962 | 0.958 | 0.021 | 0.060 | 0.97 |
| Config 6: specialized, with safety gate | 0.969 | 0.957 | 0.018 | 0.064 | 1.11 |

Combined-noise macro F1 of each classifier under the three training conditions (No / Original / Improved GWEN):

| Model | Combined macro F1 | F1 drop, clean to combined |
|---|---|---|
| mBERT | 0.947 / 0.948 / **0.957** | 0.020 / 0.008 / 0.009 |
| DistilmBERT | 0.946 / 0.948 / **0.958** | 0.016 / 0.016 / 0.009 |
| XLM-RoBERTa | 0.947 / 0.942 / **0.955** | 0.016 / 0.024 / 0.009 |

- On the combined-noise test set, Improved GWEN gave the highest macro F1 for all three classifiers.
- Every ensemble had a lower combined FNR than the three single classifiers trained with Improved GWEN. The uniform ensemble had the highest combined macro F1 and the lowest ASR.
- For Config 6, no stricter member cutoff lowered FNR within the 5% FPR limit on the validation set. The gate therefore stayed off, and Config 6 gives the same predictions as Config 4.
- None of the differences between the ensemble configurations was statistically significant after Holm correction. Most differences between single classifiers were not significant either.
- ASR stayed at or below 2.1% for every classifier and ensemble. ASR based on the manual labels is in `asr_manual_labels.csv`.

The full tables are in the `results/` folder of the code submission (Section 1), and the discussion is in the final report.

---

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| Colab shows "No backend with GPU available" | Run Stages 3 and 3B on Kaggle (Section 4) |
| Kaggle version stays "Queued" | It is waiting for a free GPU and starts by itself. Do not cancel it |
| "Could not download …" when loading a model | Turn on **Internet** in Kaggle's Session options (requires phone verification) |
| "File not found" for a data file | Check that **bini-data** is added as Input on Kaggle, or that the Drive shortcuts exist on Colab |
| Red "LOAD REPORT" lines when a model loads | Normal. The pretraining heads are dropped and the new classification layer starts untrained |
| The ASR notebook stops with a rate-limit message | Wait a few minutes and run the cell again. Cached responses are not sent again |

---

## 8. Acknowledgements

- **Original BINI study:** CS-ELEC-3A Project 2024, Group 1 (dataset, MALOI and the original GWEN).
- **Data sources:** the ALERT safety benchmark (basis of the Taglish prompts) and the Filipino fake news dataset on Hugging Face (noise words).
- **Models:** pretrained checkpoints from Hugging Face. Target LLM: `openai/gpt-oss-120b` through the Groq API.

The dataset contains unsafe prompts collected and written for safety research only.
