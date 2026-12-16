# Dialogue Summariser

A local Flask app that summarises short English conversations with BART-base fine-tuned on DialogSum
(configuration A: learning rate 5e-5, 3 epochs, batch size 16, seed 42; validation ROUGE-L 40.08).
For each conversation it shows the summary, a confidence score and a statement of what the system is for.

The trained model (`dialogue_summariser_model.zip`, about 520 MB) is too large for the repository.
It is attached to this repository's **Releases** page.

## What is in this repository

| Path | What it is |
| --- | --- |
| `notebook/Dialogue_summarization.ipynb` | Data exploration, preprocessing, baselines, training and validation (Colab, T4 GPU) |
| `colab/09_export_for_deployment.py` | Export cell: use it when the training run is still in memory in Colab |
| `colab/09_retrain_A_and_export.py` | Self-contained cell for a fresh Colab runtime: retrains configuration A and exports (about 20 min) |
| `app.py` | Flask routes |
| `inference.py` | Inference module: validation, speaker mapping, generation, confidence |
| `templates/`, `static/` | The web page |
| `scripts/evidence.py` | Parity, unseen inputs, invalid inputs and CPU timing, written to `evidence/evidence.md` |
| `tests/test_app.py` | 12 pytest tests |
| `examples/unseen/`, `examples/invalid/` | Test inputs: 4 conversations not from DialogSum, plus invalid files |
| `evidence/evidence.md` | Evidence from the Milestone 3 run on a Windows laptop |
| `setup_windows.bat`, `run_windows.bat` | Double-click setup and run scripts for Windows |
| `model/` | Empty. The unpacked model goes here. |

## Run it again from GitHub (Windows)

You need Python 3.10 or newer. Anaconda works: the setup script uses `%USERPROFILE%\anaconda3\python.exe` if it exists.

1. On this repository's page, click **Code → Download ZIP** and extract it.
2. Open **Releases** and download `dialogue_summariser_model.zip` into your **Downloads** folder. Do not unzip it.
3. Double-click `setup_windows.bat`. It creates `.venv` and installs the requirements (5 to 10 minutes; the log goes to `setup_log.txt`).
4. Double-click `run_windows.bat`. It unpacks the model into `model\`, writes `evidence\evidence.md`, runs the tests, then starts the app.
   After about 20 seconds it opens http://127.0.0.1:5000 in your browser.
5. To stop the app, close the command window. To start it again later, double-click `run_windows.bat`.

## Run it on macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
unzip ~/Downloads/dialogue_summariser_model.zip -d .
python scripts/evidence.py     # parity, unseen, invalid, timing -> evidence/evidence.md
pytest -q                      # 12 tests
python app.py                  # http://127.0.0.1:5000
```

On Linux, run `pip install torch --index-url https://download.pytorch.org/whl/cpu` first to avoid the large CUDA build.

## Make a new model (only if you change the training)

1. Open `notebook/Dialogue_summarization.ipynb` in Google Colab with a T4 GPU runtime.
2. Add `colab/09_retrain_A_and_export.py` as a new last cell and run only that cell. In a session where you have just run the whole notebook, use `colab/09_export_for_deployment.py` instead.
3. The cell downloads `dialogue_summariser_model.zip`. Attach it to a new Release, then repeat the steps above.

## API

```bash
curl -s -X POST http://127.0.0.1:5000/api/summarise -H "Content-Type: application/json" \
     -d "{\"dialogue\": \"Maya: Are you coming on Saturday?\nTom: I can't, my shift moved to the weekend.\"}"
```

## What this system is for

It writes a short draft summary of an everyday English conversation between two or a few people, in the
style of the DialogSum dataset it was trained on. It can leave things out, attach a statement to the wrong
speaker, or state details that were never said, so read it against the conversation before relying on it. The
confidence shows how sure the model is of its own wording, not whether the summary is correct. It is not for
medical, legal, HR or other decisions about people.
