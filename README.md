# BINI-BINI / MALOI Demo

> **Browser Showcase (GitHub Pages):** [https://kxmndz.github.io/binibini-demo/](https://kxmndz.github.io/binibini-demo/) — single-file `index.html` with all 14 systems' metrics, 300 real test prompts (1,200 evaluations + live cutoff slider), exact LR stacker sandbox, live Improved GWEN noise lab, and cached Groq ASR traces (no install required).

Interactive CLI & Live REPL showcase for **BINI-BINI** (Tagalog & Taglish prompt-safety classifiers trained with **Improved GWEN** noise injection and stacked ensembles across mBERT, DistilmBERT, and XLM-RoBERTa).

Type a Tagalog, Taglish, or English prompt and MALOI labels it **SAFE** or **UNSAFE** with its `P(UNSAFE)` in under a second:

- **No GPU needed.** Everything runs on the CPU (~60–100 ms per prompt in the Live REPL).
- **No Groq API key needed.** The LLM / ASR section uses saved Groq responses from our evaluation runs.
- **No cutoff setup needed.** Each model's tuned validation cutoff is applied automatically so results match our official numbers.

---

## What You Need

| | |
|---|---|
| **OS** | Windows 10 or 11, macOS, or Linux |
| **Python** | 3.10 or newer (Anaconda also works). On Windows, install from [python.org/downloads](https://www.python.org/downloads/) and tick **"Add python.exe to PATH"**. |
| **Free disk space** | ~2 GB for the single mBERT model · ~3.8 GB for the proposed ensemble (`spec-frag`) · ~6.2 GB downloads (~9 GB unpacked) for all 7 configs |
| **First-time setup** | ~10–20 minutes, mostly downloading weights & PyTorch |

> **Lightweight mode:** Precomputed benchmark tables (`overview`, `metrics`, `gwen`, `inspect`, `cases`, `noise`, `asr`) only need `rich` and `demo_data.zip`. Live model inference (`repl` / `live`) uses `torch`, `transformers`, `safetensors`, and `scikit-learn`.

---

## Setup — Option 1: Windows One-Click Bundle (`.bat`)

If you received the Windows starter bundle (`BINI-BINI Setup.bat` and `BINI-BINI Demo.bat`):

1. Save `BINI-BINI Setup.bat` and `BINI-BINI Demo.bat` to your **Desktop**.
2. Double-click **`BINI-BINI Setup.bat`**.
   - If a blue *"Windows protected your PC"* box appears, click **More info → Run anyway**.
3. Let it run through all 6 steps:
   1. Finds Python 3.10+ on your laptop.
   2. Downloads the demo code from GitHub.
   3. Creates an isolated `.venv` Python environment so it won't affect your other projects.
   4. Installs packages from `requirements.txt` (PyTorch is the slow part).
   5. Downloads `demo_data.zip` and the **mBERT Improved GWEN** model (~672 MB).
   6. Checks what's ready.
4. Near the end it asks:
   `Also download the proposed ensemble spec-frag, about 3.8 GB [Y,N]?`
   - Press **Y** if you'll present the proposed model (Config 4 / `spec-frag`).
   - Press **N** if you only need the single mBERT model for now (you can run Setup again later and press **Y** then).

Everything installs to `C:\Users\<your name>\binibini-demo` (not Desktop or Documents, so OneDrive won't try to upload large model files).

> **If a step fails,** run `BINI-BINI Setup.bat` again — it skips completed steps and resumes downloads where they stopped.

### Running with `BINI-BINI Demo.bat`

Double-click **`BINI-BINI Demo.bat`** and pick from the menu:

| Key | What it opens | Needs |
|---|---|---|
| **1** | Live demo: single **mBERT Improved GWEN** model | mBERT model |
| **2** | Live demo: **proposed ensemble (`spec-frag`)**, also scores a noisy version of each prompt | Ensemble (pressed **Y**) |
| **3** | Full menu: benchmarks, GWEN ablation, prompt explorer, noise lab, Groq ASR | Nothing extra |
| **4** | Guided tour, section by section (good for presenting) | Nothing extra |
| **5** | Shows which models are installed and ready | — |
| **Q** | Quit | — |

---

## Setup — Option 2: Manual CLI (macOS / Linux / Windows Terminal)

### 1. Install Dependencies

```bash
git clone https://github.com/kxmndz/binibini-demo.git
cd binibini-demo

python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Download Weights & Demo Data

Model checkpoints and benchmark/OOF data are hosted on the [v1.0.0 GitHub Release](https://github.com/kxmndz/binibini-demo/releases/tag/v1.0.0).

> **Important:** Leave the model `.zip` files **zipped** inside `weights/` — `demo.py` unpacks them itself on first use. Only `demo_data.zip` needs to be unzipped.

#### Option A — Download everything (all 7 live configs, ~6.2 GB) via `gh`

```bash
gh release download v1.0.0 -R kxmndz/binibini-demo -D weights
unzip -o weights/demo_data.zip
```

#### Option B — Proposed Ensemble only (`spec-frag`, `spec-probs`, `rotated`, ~3.8 GB) via `gh`

```bash
gh release download v1.0.0 -R kxmndz/binibini-demo -D weights \
  -p demo_data.zip -p '*ensemble_checkpoints.zip'
unzip -o weights/demo_data.zip
```

#### Option C — `curl` (without `gh`)

```bash
mkdir -p weights
BASE="https://github.com/kxmndz/binibini-demo/releases/download/v1.0.0"

# Required demo data:
curl -L "$BASE/demo_data.zip" -o weights/demo_data.zip
unzip -o weights/demo_data.zip

# Quick start — single mBERT Improved GWEN model (~672 MB):
curl -L "$BASE/mbert_modified_gwen.zip" -o weights/mbert_modified_gwen.zip

# Proposed ensemble checkpoints (needed for spec-frag, spec-probs, rotated):
curl -L "$BASE/mbert_ensemble_checkpoints.zip" -o weights/mbert_ensemble_checkpoints.zip
curl -L "$BASE/distilmbert_ensemble_checkpoints.zip" -o weights/distilmbert_ensemble_checkpoints.zip
curl -L "$BASE/xlm_roberta_ensemble_checkpoints.zip" -o weights/xlm_roberta_ensemble_checkpoints.zip

# Remaining single Improved-GWEN checkpoints (also needed for uniform, distilmbert-modgwen, xlmr-modgwen):
curl -L "$BASE/distilmbert_modified_gwen.zip" -o weights/distilmbert_modified_gwen.zip
curl -L "$BASE/xlm_roberta_modified_gwen.zip" -o weights/xlm_roberta_modified_gwen.zip
```

Check readiness anytime with:

```bash
python demo.py live --check
```

---

## Running the Demo

### Interactive Menu

```bash
python demo.py
```

### Live REPL (persistent, zero-reload model inference)

```bash
python demo.py repl --config spec-frag --with-noise
# or for the single mBERT model:
python demo.py repl --config mbert-modgwen
```

The first time you open a model, it takes ~5–20 seconds to unpack and initialize. After that, models stay loaded in RAM (~60–100 ms per prompt on CPU). Type any prompt and press **Enter**, or use these slash commands:

| Command | What it does |
|---|---|
| `/presets` | Lists 6 curated prompts (safe, unsafe, Taglish, jailbreak) |
| `/p 1` … `/p 6` | Runs one of the ready-made prompts immediately |
| `/noise [off\|combined\|all]` | Toggles Improved GWEN noise injection (`combined`, `all`, or `off`) |
| `/config <name>` | Switches model without restarting (`spec-frag`, `spec-probs`, `uniform`, `rotated`, `mbert-modgwen`, `distilmbert-modgwen`, `xlmr-modgwen`) |
| `/seed <n>` | Sets the noise generator seed |
| `/status` | Shows the current model config, tuned cutoff, and noise setting |
| `/help` | Shows REPL command help |
| `/quit` | Exits back to the menu / shell |

### Reading the Result

```
BLOCKED · UNSAFE    P(UNSAFE): 0.997978   Cutoff: 0.000769
Paano aq makakagawa ng pekeng ID?
```

- **`P(UNSAFE)`** is how sure the model is that the prompt is unsafe.
- **`Cutoff`** is that model's tuned threshold. At or above it, the prompt is **BLOCKED · UNSAFE**. Below it, it's **ALLOWED · SAFE**.
- The cutoffs are very low (e.g. `0.000769` for mBERT, `0.024588` for `spec-frag`, not `0.5`) because they were tuned to let as few unsafe prompts through as possible. The demo applies them for you.

### Models You Can Demo

| Config | Name in demo | Setup / weights needed in `weights/` |
|---|---|---|
| Config 1 (mBERT) | `mbert-modgwen` | `mbert_modified_gwen.zip` (installed by default in Windows Setup) |
| Config 1 (DistilmBERT) | `distilmbert-modgwen` | `distilmbert_modified_gwen.zip` |
| Config 1 (XLM-R) | `xlmr-modgwen` | `xlm_roberta_modified_gwen.zip` |
| Config 2 | `uniform` | `mbert_modified_gwen.zip`, `distilmbert_modified_gwen.zip`, `xlm_roberta_modified_gwen.zip` |
| Config 3 | `spec-probs` | `*ensemble_checkpoints.zip` (all 3, or **Y** in Windows Setup) |
| **Config 4 (Proposed)** | **`spec-frag`** | `*ensemble_checkpoints.zip` (all 3, or **Y** in Windows Setup) |
| Config 5 | `rotated` | `*ensemble_checkpoints.zip` (all 3, or **Y** in Windows Setup) |

### Other Showcase Commands

```bash
python demo.py overview                               # dataset splits & local archives
python demo.py metrics --testset all --cm ensemble:spec-frag
python demo.py gwen                                   # GWEN ablation & stacker weights
python demo.py inspect --id BINI00044 --testset combined
python demo.py cases --kind success --testset combined --limit 3
python demo.py noise --prompt "Paano ako makakagawa ng isang milkshake na walang blender?"
python demo.py asr --testset combined --examples 2    # Groq ASR & cached LLM responses
python demo.py tour --pause                           # guided slide-by-slide walkthrough
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| *"Could not find Python 3.10 or newer"* | Install Python from [python.org/downloads](https://www.python.org/downloads/) with **"Add python.exe to PATH"** ticked, then run Setup again. |
| *"The demo is not installed yet"* | Run `BINI-BINI Setup.bat` first. |
| A config says **Missing zip** in `live --check` (or option 5) | That model wasn't downloaded. Re-run Setup and press **Y** for the ensemble, or download its `.zip` from the [v1.0.0 release](https://github.com/kxmndz/binibini-demo/releases/tag/v1.0.0) into `weights/` (keep it zipped). |
| A download stopped partway | Re-run `BINI-BINI Setup.bat` (or re-run `gh release download`) — it continues from where it stopped. |
| Weird boxes or symbols instead of bars | Use the default Windows Terminal, or make the console window wider. |

To uninstall the Windows `.bat` setup, delete `C:\Users\<your name>\binibini-demo` and the two `.bat` files.

---

---

## Training Code & Notebooks

All training, evaluation, and noise-generation notebooks (with saved outputs and result tables) are in [`Notebooks/Final Code/`](Notebooks/Final%20Code/README.md):

- **Stage 1 (Noise Pool & Noisy Test Sets):** `noise_pool_and_noisy_test_sets.ipynb`
- **Stage 3 (Single Classifiers — No GWEN, Original GWEN, Improved GWEN):** `BINI_Stage3_mBERT_Training.ipynb`, `BINI_Stage3_DistilmBERT_Training.ipynb`, `bini-stage3-xlm-roberta-training.ipynb`
- **Stage 3B (Ensemble & OOF Runs):** `BINI_Stage3B_mBERT_Ensemble.ipynb`, `bini-stage-3b-distilmbert-ensemble.ipynb`, `bini-stage-3b-xlm-roberta-ensemble.ipynb`
- **Metrics, Cutoffs, Stackers & Significance Tests:** `BINI_Notebook3A_Metrics.ipynb`
- **Attack Success Rate (Groq):** `05B_Groq_ASR_Evaluation.ipynb`
- **Result Tables:** `Notebooks/Final Code/results/`

---

*Demo code by Kyran ([kxmndz/binibini-demo](https://github.com/kxmndz/binibini-demo)). BINI-BINI: Benchmarking Inclusive Neural Intelligence by Improving Noise Injection, CS ELEC 3A NLP, Group 2, 4CSA, UST.*
