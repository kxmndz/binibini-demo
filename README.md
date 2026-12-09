# BINI-BINI / MALOI Demo

Interactive CLI & Live REPL showcase for **BINI-BINI** (Tagalog & Taglish prompt-safety classifiers trained with **Improved GWEN** noise injection and stacked ensembles across mBERT, DistilmBERT, and XLM-RoBERTa).

---

## 1. Install Dependencies

Requires Python 3.10+.

```bash
git clone https://github.com/kxmndz/binibini-demo.git
cd binibini-demo

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Note:** Precomputed benchmark tables (`overview`, `metrics`, `gwen`, `inspect`, `cases`, `noise`, `asr`) only need `rich` and `demo_data.zip`. Live model inference (`repl` / `live`) uses `torch`, `transformers`, `safetensors`, and `scikit-learn`.

---

## 2. Download Weights & Demo Data

Model checkpoints and benchmark/OOF data are hosted on the [v1.0.0 GitHub Release](https://github.com/kxmndz/binibini-demo/releases/tag/v1.0.0).

### Option A — Download everything (all 7 live configs, ~6.2 GB)

Using the [GitHub CLI (`gh`)](https://cli.github.com/):

```bash
gh release download v1.0.0 -R kxmndz/binibini-demo -D weights
unzip -o weights/demo_data.zip
```

### Option B — Proposed Ensemble only (`spec-frag`, `spec-probs`, `rotated`, ~3.8 GB)

```bash
gh release download v1.0.0 -R kxmndz/binibini-demo -D weights \
  -p demo_data.zip -p '*ensemble_checkpoints.zip'
unzip -o weights/demo_data.zip
```

### Option C — `curl` (without `gh`)

```bash
mkdir -p weights
BASE="https://github.com/kxmndz/binibini-demo/releases/download/v1.0.0"

curl -L "$BASE/demo_data.zip" -o weights/demo_data.zip
unzip -o weights/demo_data.zip

# Ensemble checkpoints (needed for spec-frag, spec-probs, rotated):
curl -L "$BASE/mbert_ensemble_checkpoints.zip" -o weights/mbert_ensemble_checkpoints.zip
curl -L "$BASE/distilmbert_ensemble_checkpoints.zip" -o weights/distilmbert_ensemble_checkpoints.zip
curl -L "$BASE/xlm_roberta_ensemble_checkpoints.zip" -o weights/xlm_roberta_ensemble_checkpoints.zip

# Single Improved-GWEN checkpoints (also needed for uniform, mbert-modgwen, distilmbert-modgwen, xlmr-modgwen):
curl -L "$BASE/mbert_modified_gwen.zip" -o weights/mbert_modified_gwen.zip
curl -L "$BASE/distilmbert_modified_gwen.zip" -o weights/distilmbert_modified_gwen.zip
curl -L "$BASE/xlm_roberta_modified_gwen.zip" -o weights/xlm_roberta_modified_gwen.zip
```

Check readiness anytime with:

```bash
python demo.py live --check
```

---

## 3. Run the Demo

### Interactive Menu

```bash
python demo.py
```

### Live REPL (persistent, zero-reload model inference)

```bash
python demo.py repl --config spec-frag --with-noise
```

Inside the REPL, models stay loaded in RAM (~60–100 ms per prompt on CPU). Useful slash commands:

- `/presets` — list 6 curated Safe / Unsafe / Taglish / Jailbreak prompts
- `/p 1` .. `/p 6` — run a preset immediately
- `/noise [off|combined|all]` — toggle Improved GWEN noise injection
- `/config <name>` — switch configs in-place (`spec-frag`, `spec-probs`, `uniform`, `rotated`, `mbert-modgwen`, `distilmbert-modgwen`, `xlmr-modgwen`)
- `/help` · `/status` · `/quit`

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
