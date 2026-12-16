# dialogue-summariser
Milestone 3: Application and deployment
Dialogue summarisation with fine-tuned BART-base · Dec 16, 2026 · @Jaya
Overview
The fine-tuned BART-base summariser now runs as a local Flask application on a Windows laptop CPU. A user pastes or uploads a conversation and gets back a summary, a confidence score and a statement of what the system is for. The deployed model is configuration A (learning rate 5e-5, 3 epochs, batch size 16). It was retrained in a fresh Colab runtime with the same seed, data split and settings, and reaches validation ROUGE-L 40.08, against 40.45 in the original run and 21.94 for the Lead-2 baseline.
The milestone brief is written for classifiers, so two terms are adapted for a sequence-to-sequence model:
• Prediction is the generated summary, not a class label. There is no label map; the tokenizer files define the output vocabulary.
• Confidence is the geometric mean of the probabilities the model gives to each token of its own summary: exp(mean log p). It is computed by re-scoring the beam-search output with one teacher-forced forward pass. The parity check compares these probabilities (mean, minimum and total log-probability) between notebook and app.
All four kinds of evidence came from running the app on the laptop (Intel CPU, 4 threads, Windows 11, Python 3.13.9, torch 2.15.0 CPU). Parity passes for all three inputs, all nine invalid inputs return a message, and one prediction takes a median of 2.35 s. All 12 pytest tests pass.
1. The export
Seven files leave Colab in one zip, dialogue_summariser_model.zip, which unzips to a model/ folder. Together they are everything the app needs: weights, architecture, decoding settings, tokenizer, preprocessing limits, confidence calibration and the parity reference. A new notebook cell, Section 9, writes them. It runs after Section 8 and reuses its objects (RESULTS, best_name, GEN_KW, MAX_IN, clean_text, val_eval).
File
What it holds
Why the app needs it
model.safetensors
Fine-tuned weights of the best checkpoint, float32 (about 560 MB)
The model itself; float32 is what a laptop CPU runs, and it keeps parity exact
config.json
BART-base architecture: 6+6 layers, hidden size 768, vocabulary 50,265, special-token ids
Rebuilds the network before the weights are loaded
generation_config.json
num_beams=4, max_new_tokens=88, no_repeat_ngram_size=3, early_stopping=True
Same decoding as the notebook evaluation
tokenizer.json, tokenizer_config.json
Byte-level BPE vocabulary, merges and special tokens
Text ↔ token ids; this is the summariser's equivalent of a label map
inference_config.json
Selected run, MAX_IN=512, minimum 10 words, decoding settings, confidence definition, validation confidence percentiles, Spearman ρ with ROUGE-L, validation metrics, library versions
Input limits and the confidence bands shown to the user; a record of what was deployed
parity_reference.json
Three validation dialogues with the summary, confidence, minimum token probability and log-probability, computed on CPU in float32
Ground truth for the parity check
The core of the export cell (full cell: colab/09_export_for_deployment.py):
EXPORT_DIR = "export/model"
best_ckpt = RESULTS[best_name]["ckpt"]                       # outputs/ckpt_A_lr5e-5

# 9.1 weights, model config, generation settings, tokenizer
export_model = AutoModelForSeq2SeqLM.from_pretrained(best_ckpt).float().eval()
export_tok   = AutoTokenizer.from_pretrained(best_ckpt)
export_model.generation_config.update(**GEN_KW)
export_model.save_pretrained(EXPORT_DIR)     # config.json, generation_config.json, model.safetensors
export_tok.save_pretrained(EXPORT_DIR)       # tokenizer files

# 9.2 confidence = geometric mean of token probabilities of the generated summary
@torch.no_grad()
def notebook_predict(model, tokenizer, text, dev="cpu"):
    enc = tokenizer(clean_text(text), max_length=MAX_IN, truncation=True, return_tensors="pt").to(dev)
    seq = model.to(dev).generate(**enc, **GEN_KW)[0]                 # [</s>, <s>, ..., </s>]
    logits = model(**enc, decoder_input_ids=seq[None, :-1]).logits[0].float()
    target = seq[1:]
    lp = torch.log_softmax(logits, -1).gather(-1, target[:, None]).squeeze(-1)
    lp = lp[(target != tokenizer.pad_token_id) & (target != tokenizer.bos_token_id)]
    return {"summary": tokenizer.decode(seq, skip_special_tokens=True).strip(),
            "confidence": float(lp.mean().exp()), "min_token_prob": float(lp.exp().min()),
            "seq_logprob": float(lp.sum()), "n_tokens": int(lp.numel())}

# 9.3 parity reference: three validation dialogues on CPU, float32
parity = [{"id": f"val_eval[{i}]", "dialogue": val_eval["dialogue"].iloc[i],
           **notebook_predict(export_model, export_tok, val_eval["dialogue"].iloc[i])} for i in (0, 1, 2)]
json.dump({"device": "cpu", "dtype": "float32", "cases": parity}, open(f"{EXPORT_DIR}/parity_reference.json", "w"))

# 9.4 confidence over all 492 validation dialogues -> percentiles for the bands + Spearman with ROUGE-L
# 9.5 inference_config.json   9.6 zip and files.download()
Two choices matter for the report. The weights are exported in float32 rather than the float16 used for training under autocast, so the CPU app and the reference compute the same numbers. Section 9.4 measures how well confidence tracks quality. On the 492 validation dialogues, Spearman ρ between confidence and per-dialogue ROUGE-L is 0.339, a weak-to-moderate positive relationship. Confidence quartiles are p25 = 0.640, p50 = 0.709 and p75 = 0.767, with p10 = 0.567 and p90 = 0.810. The app's low, typical and high bands use these quartiles, so they mean "compared with validation summaries", not a calibrated probability of being correct.
The Colab runtime had reset since training, so the export cell actually used, colab/09_retrain_A_and_export.py, first retrains configuration A. It uses the same cleaning, leakage removal and seed, and checks that the split again has 12,325 training rows and 492 validation dialogues. The earlier notebook outputs were not re-run. The retrain reached ROUGE-1 47.90, ROUGE-2 23.03 and ROUGE-L 40.08 at epoch 3. It ran on torch 2.14.1 and transformers 5.24.1.
2. The design
The app has four layers, and each knows only the one below it. Flask moves text in and results out; all model logic sits in one inference module, which can be tested without a web server.
[widget]
A request goes down the left arrows and the result comes back up the right ones. The model is loaded once at start-up, not per request, so each request pays only for generation.
Layer
File
What lives there
What does not
Browser
templates/index.html, static/style.css
Form, example buttons, result card, purpose statement; no JavaScript framework
Any model logic
Flask route
app.py
Routing, upload checks (.txt only, 100 KB, UTF-8), error pages, JSON API, logging
Torch, tokenizer, thresholds
Inference module
inference.py
Summariser.prepare() (validation, speaker mapping, clean_text identical to the notebook), predict() (generation, confidence, band, unsupported-word check), PURPOSE text
HTTP, HTML
Model
model/
The exported artefacts from Section 1
Code
Project layout:
dialogue-summariser/
├── app.py                  Flask routes
├── inference.py            Summariser: validate → clean → generate → score
├── model/                  unzipped from Colab (not in git)
├── templates/index.html
├── static/style.css
├── examples/unseen/*.txt   4 dialogues written for testing
├── examples/invalid/       empty, too short, prose, .pdf, non-UTF-8
├── scripts/evidence.py     parity, unseen, invalid, timing → evidence/evidence.md
├── tests/test_app.py       pytest, 12 tests
├── colab/09_export_for_deployment.py
├── requirements.txt
└── README.md
3. The interface
One page serves input and result. The user pastes a conversation (one turn per line as Name: what they said, or DialogSum #Person1#: tags) or uploads a .txt file. Four example buttons fill the box with the unseen test dialogues.
Figure 1. Input. The flatmates dialogue entered, with the purpose statement visible before anything is submitted.
 
Figure 2. Result. The result card shows:
• Prediction: the summary, with speaker names put back in place of #PersonN# tags.
• Confidence: a bar and a three-decimal value, plus its band against the validation quartiles (low, typical or high).
• Supporting facts: the lowest token probability, summary and input token counts, and CPU time.
• Warnings, when they apply: input cut to 512 tokens, or names and numbers in the summary that never appear in the conversation. This is the same check as notebook Section 8, which flagged 4.1% of validation summaries.
• What this system is for: the purpose statement below.
 
For the flatmates dialogue, the app summarised "Sam complains to Jordan about the pile of pans in the sink. They decide to make a rota." It reported confidence 0.676 (typical), lowest token probability 0.028 and 28 summary tokens, and took 4.62 s on the laptop CPU. The speaker names were mapped to tags for the model and back again.
Figure 3. Invalid input. A .pdf upload is refused with a message instead of a crash.
 
The purpose statement, shown on every page (PURPOSE in inference.py):
This tool writes a short draft summary of an everyday English conversation between two or a few people, in the style of the DialogSum dataset it was trained on. It can leave things out or state details that were never said, so read it against the conversation before relying on it. The confidence shows how sure the model is of its own wording, not whether the summary is correct. It is not for medical, legal, HR or other decisions about people.
4. Testing evidence
One command, python scripts/evidence.py, produces all four kinds of evidence on the laptop. It writes them to evidence/evidence.md, and the tables below take the same shape. It exits non-zero if parity fails or any invalid input crashes. The same checks run as 12 pytest tests (pytest -q).
4.1 Parity: notebook vs application
The three val_eval dialogues in parity_reference.json were scored in Colab by notebook_predict() (CPU, float32). The app's Summariser.predict() scores them again on the laptop. Pass = identical summary text and every probability equal when rounded to 3 decimal places.
Input
Summary identical
Confidence (notebook / app)
Lowest token prob. (notebook / app)
Log-probability (notebook / app)
val_eval[0]
Yes
0.5697 / 0.5697
0.0000 / 0.0000
−15.1924 / −15.1924
val_eval[1]
Yes
0.6994 / 0.6994
0.1998 / 0.1998
−8.2232 / −8.2232
val_eval[2]
Yes
0.7201 / 0.7201
0.0578 / 0.0578
−8.5381 / −8.5382
The three summaries, identical in both environments:
1.  #Person2# has trouble breathing lately. #Person1# will send #Person3# to a pulmonary specialist for tests.
2.  #Person1# invites Jimmy to go to the gym. Jimmy refuses because he's on a weekly schedule.
3.  #Person1# wants to stop eating unhealthy foods. #Person2# says fruits, vegetables, and chicken are healthy.
Parity passes. Every value agrees to 3 decimal places, and all but one agree to 4; the exception is a log-probability that differs by 0.0001. This holds even though the two sides used different software: Colab ran torch 2.14.1 (CUDA build, scoring on CPU) with transformers 5.24.1, and the laptop ran torch 2.15.0 (CPU build) with transformers 5.22.1. Parity relies on float32 on both sides; Colab's float16 GPU outputs would differ slightly and are not the reference.
4.2 Unseen inputs
Four conversations were written for this project and are not from DialogSum. Three use real names, which tests the speaker mapping; one uses DialogSum tags.
Input (examples/unseen/)
What happens in it
App summary
Confidence
Band
Verdict
1_dentist_reschedule.txt
Priya moves a check-up from Thursday 10:00 to Friday 16:00
Priya wants to move the check-up to Friday at four. Receptionist offers Friday.
0.591
low
Correct; slightly repetitive, and leaves out the form reminder
2_flatmates_dishes.txt
Sam and Jordan agree a washing-up rota
Sam complains to Jordan about the pile of pans in the sink. They decide to make a rota.
0.676
typical
Correct and concise; leaves out the day split
3_headphones_return.txt
Customer returns faulty headphones and chooses a refund
#Person2# tells #Person1# the left side of the wireless headphones keeps cutting out. The refund will go back on the card.
0.618
low
Mostly correct, but reverses the speakers: the customer (#Person1#) reports the fault
4_thesis_extension.txt
Student gets 10 days' extension, draft due Friday
Dr Okafor tells Supervisor that his laptop died last week and he lost about two chapters of notes. He asks for ten days to rebuild the missing parts properly.
0.668
typical
Wrong: the student's problem is given to Dr Okafor, who is the supervisor, and the student asked for two weeks, not ten days
Two of the four summaries are faithful. The other two mix up who said what, which is the model's main weakness outside DialogSum. The thesis case also shows why the purpose statement says confidence is not correctness: its wrong summary scored 0.668, "typical", higher than the correct dentist summary at 0.591. The unsupported-word check flagged nothing in any of the four. Every name in the summaries appears somewhere in the conversation, so that check cannot catch a name attached to the wrong person.
4.3 Invalid inputs
Every case below goes through the real /summarise route on the laptop and returns a message, not a crash.
Case
HTTP status
Message shown to the user
Empty text box
400
The input is empty. Paste a conversation or upload a .txt file.
Whitespace only
400
The input is empty. Paste a conversation or upload a .txt file.
Too short (Anna: Hi! / Ben: Hello, how are you?)
400
The conversation is too short (7 words). The model was trained on dialogues of at least 10 words.
Prose, not a dialogue
400
This does not look like a conversation. Put each turn on its own line as 'Name: what they said' (at least two turns), or use #Person1#: / #Person2#: tags.
Wrong file type (report.pdf)
400
'report.pdf' is not a supported file type. Upload a plain-text .txt file or paste the conversation into the box.
Image file (photo.png)
400
'photo.png' is not a supported file type. Upload a plain-text .txt file or paste the conversation into the box.
.txt that is not UTF-8
400
'latin_bytes.txt' is not UTF-8 text. Save it as plain text (UTF-8) and try again.
Upload over 100 KB
413
The upload is larger than 100 KB. This model is built for short conversations.
JSON API, empty dialogue
400
{"error": "The input is empty. ..."}
Any other exception is logged and shown as a generic 500 message, so the page never shows a stack trace.
4.4 Time for one prediction on the laptop CPU
The evidence script runs the dentist dialogue once to warm up, then times 10 runs. Each run is beam search with 4 beams plus the confidence forward pass, float32, with PyTorch's default thread count.
Laptop CPU
Threads
Median
Fastest
Slowest
One request through Flask
Intel64 Family 6 Model 140, Windows 11
4
2.35 s
2.29 s
2.47 s
2.37 s
Across the four unseen dialogues, single predictions took 2.4 to 3.4 s, rising with the length of the conversation. The single run in Figure 2 took 4.62 s, longer than the timed runs: a one-off timing varies with whatever else the laptop is doing, so the median of 10 runs is the figure to report.
For comparison, the notebook measured 39.2 ms per dialogue on a Tesla T4 GPU, batched 32 at a time in float16.
5. How to run it
These commands are the ones in README.md. The app needs Python 3.10 or newer and runs on CPU; no GPU is required.
The code is published at github.com/jaya2501/dialogue-summariser, in the dialogue-summariser-github folder. The trained model, dialogue_summariser_model.zip (493 MB), is attached to release v1.0. To run it from GitHub on Windows: download the repository with Code → Download ZIP and extract it. Save the model zip to Downloads without unzipping it. Then double-click setup_windows.bat once, followed by run_windows.bat.
Step 1, Colab. Run Dialogue_summarization.ipynb to the end. Then paste colab/09_export_for_deployment.py as a new last cell and run it. It downloads dialogue_summariser_model.zip.
Step 2, laptop (macOS / Linux):
cd dialogue-summariser
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
unzip ~/Downloads/dialogue_summariser_model.zip -d .
python app.py
Step 2, laptop (Windows PowerShell):
cd dialogue-summariser
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Expand-Archive $HOME\Downloads\dialogue_summariser_model.zip -DestinationPath .
python app.py
Open http://127.0.0.1:5000 and stop the server with Ctrl+C. On Linux, run pip install torch --index-url https://download.pytorch.org/whl/cpu first to avoid the multi-gigabyte CUDA build.
Step 3, evidence and tests:
python scripts/evidence.py     # writes evidence/evidence.md
pytest -q                      # 12 tests
requirements.txt pins transformers==5.22.1, the version used in Colab, and flask==3.1.3, with torch>=2.5 and safetensors>=0.4.
Draft of report Section VIII: Application and deployment
This is the condensed text for the final report. Every figure in it comes from the laptop run and the retrained model.
VIII. Application and Deployment
The selected configuration (A, learning rate 5e-5) was retrained in a fresh Colab runtime with the original seed and data split, reaching validation ROUGE-L 40.08 (40.45 originally). It was exported as float32 safetensors weights, together with the model and generation configuration (4 beams, 88 new tokens, no repeated trigrams), the tokenizer, and an inference configuration. That configuration records the 512-token input limit, the confidence definition and the validation confidence quartiles. A local Flask application serves the model in four layers: browser, Flask routes (app.py), an inference module (inference.py) that alone loads and calls the model, and the exported model folder. The model is loaded once at start-up.
Because the model generates text rather than a class, confidence is defined as the geometric mean of the token probabilities of the generated summary, obtained by teacher-forced re-scoring. On validation it correlates only weakly to moderately with per-dialogue ROUGE-L (Spearman ρ = 0.339). It is therefore shown as a band relative to validation summaries, not as a probability of being correct. The interface shows the summary, its confidence and band, a warning for names or numbers absent from the conversation, and a statement that the tool drafts summaries of everyday English conversations and is not for decisions about people.
Three validation dialogues gave identical summaries in the notebook and the application, and every probability agreed to three decimal places, across different torch and transformers versions. Of four conversations written for this project, two were summarised faithfully; two attributed statements to the wrong speaker, one of them at a "typical" confidence of 0.668. This shows that confidence does not detect factual errors. Nine invalid inputs (empty text, whitespace, too short, prose, PDF, PNG, non-UTF-8 text, an upload over 100 KB, an empty API body) each returned a 4xx message rather than an error. One prediction took a median of 2.35 s on a 4-thread Intel laptop CPU, compared with 39.2 ms per dialogue batched on a T4 GPU. All 12 automated tests pass.
