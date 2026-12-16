# Dialogue Summariser

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/jaya2501/dialogue-summariser?quickstart=1)

A local Flask app that summarises short English conversations with BART-base fine-tuned on DialogSum
(configuration A: learning rate 5e-5, 3 epochs, batch size 16, seed 42; validation ROUGE-L 40.08).
For each conversation it shows the summary, a confidence score and a statement of what the system is for.

All code is in [`dialogue-summariser-github/`](dialogue-summariser-github). The trained model
(`dialogue_summariser_model.zip`, 493 MB) is too large for the repository. It is attached to release
[v1.0](https://github.com/jaya2501/dialogue-summariser/releases/tag/v1.0).

## Run it in GitHub Codespaces (no install, starts automatically)

1. Click **Open in GitHub Codespaces** above, then **Create codespace**.
2. Wait about 5 minutes the first time. The codespace installs the requirements, downloads the model from release v1.0, then **starts the app by itself**.
3. When the app is ready, Codespaces opens it in a new browser tab (port 5000). If the tab does not open, go to the **Ports** panel and click the globe icon next to port 5000.

To run the evidence and tests as well, open a new terminal and run:

```bash
cd dialogue-summariser-github
python scripts/evidence.py     # parity, unseen inputs, invalid inputs, CPU timing -> evidence/evidence.md
pytest -q                      # 12 tests
```

The app keeps running in the first terminal; stop it with Ctrl+C. Stop the codespace from github.com/codespaces when you are done, to save your free hours.

## Run it on your own computer

You need Python 3.10 or newer; no GPU is required.

1. Click **Code → Download ZIP** and extract it.
2. Download `dialogue_summariser_model.zip` from release v1.0 into your **Downloads** folder. Do not unzip it.
3. Open the `dialogue-summariser-github` folder.

**Windows:** double-click `setup_windows.bat` once, then `run_windows.bat`. Or, in PowerShell:

```powershell
cd dialogue-summariser-github
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Expand-Archive $HOME\Downloads\dialogue_summariser_model.zip -DestinationPath .
python scripts\evidence.py
pytest -q
python app.py                  # http://127.0.0.1:5000
```

**macOS / Linux:**

```bash
cd dialogue-summariser-github
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
unzip ~/Downloads/dialogue_summariser_model.zip -d .
python scripts/evidence.py
pytest -q
python app.py                  # http://127.0.0.1:5000
```

## What is in the repository

| Path (inside `dialogue-summariser-github/`) | What it is |
| --- | --- |
| `notebook/Dialogue_summarization.ipynb` | Exploration, preprocessing, baseline, training and validation (Colab, T4 GPU) |
| `colab/09_export_for_deployment.py` | Export cell, for when the training run is still in memory |
| `colab/09_retrain_A_and_export.py` | Self-contained cell for a fresh Colab runtime: retrains configuration A, then exports |
| `app.py` | Flask routes |
| `inference.py` | Inference module: validation, speaker mapping, generation, confidence |
| `templates/`, `static/` | The web page |
| `scripts/evidence.py` | Milestone 3 evidence, written to `evidence/evidence.md` |
| `tests/test_app.py` | 12 pytest tests |
| `examples/` | 4 unseen conversations and the invalid-input files |
| `setup_windows.bat`, `run_windows.bat` | Double-click setup and run scripts for Windows |

## What this system is for

It writes a short draft summary of an everyday English conversation between two or a few people, in the
style of the DialogSum dataset it was trained on. It can leave things out, attach a statement to the wrong
speaker, or state details that were never said, so read it against the conversation before relying on it.
The confidence shows how sure the model is of its own wording, not whether the summary is correct. It is
not for medical, legal, HR or other decisions about people.
