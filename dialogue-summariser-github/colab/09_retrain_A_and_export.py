# =====================================================================================
# 9. Retrain the selected configuration (A) and export for deployment (Milestone 3)
# Self-contained: runs in a FRESH Colab runtime (T4 GPU) without re-running the cells above,
# so their saved outputs stay unchanged. Same data cleaning, leakage removal, seed and
# hyper-parameters as Sections 2, 3, 6 and 7 (config A: lr 5e-5, 3 epochs, batch 16, no augmentation).
# About 20 minutes on a T4. Ends by downloading dialogue_summariser_model.zip.
# =====================================================================================
!pip -q install datasets transformers evaluate rouge_score accelerate

import os, re, time, json, shutil, platform, datetime
import numpy as np, pandas as pd, torch, transformers, evaluate
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq,
                          get_linear_schedule_with_warmup, set_seed)

SEED, MODEL_NAME, OUT_DIR = 42, "facebook/bart-base", "outputs"
MAX_IN, MAX_OUT = 512, 88                                   # as computed in Section 2
GEN_KW = dict(num_beams=4, max_new_tokens=MAX_OUT, no_repeat_ngram_size=3, early_stopping=True)
CFG = {"name": "A_lr5e-5", "lr": 5e-5, "epochs": 3, "bs": 16}
os.makedirs(OUT_DIR, exist_ok=True)
device = torch.device("cuda"); use_amp = True
set_seed(SEED)
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
rouge = evaluate.load("rouge")

# --- data: cleaning and leakage removal exactly as Sections 2-3 ------------------------
ds = load_dataset("knkarthick/dialogsum")
clean_text = lambda s: re.sub(r"\s+", " ", s).strip()
def clean_df(df):
    d = df.dropna(subset=["dialogue", "summary"]).copy()
    d["dialogue"], d["summary"] = d["dialogue"].map(clean_text), d["summary"].map(clean_text)
    keep = (d["dialogue"].str.split().str.len() >= 10) & (d["summary"].str.split().str.len() >= 5)
    return d[keep].reset_index(drop=True)
train_clean, val_clean = clean_df(ds["train"].to_pandas()), clean_df(ds["validation"].to_pandas())
norm_key   = lambda s: re.sub(r"\s+", " ", s).strip().lower()
prefix_key = lambda s: " ".join(norm_key(s).split()[:12])
train_clean["key"], val_clean["key"] = train_clean["dialogue"].map(norm_key), val_clean["dialogue"].map(norm_key)
test_keys   = {norm_key(x) for x in ds["test"]["dialogue"]}
test_prefix = {prefix_key(x) for x in ds["test"]["dialogue"]}
va_k, va_p  = set(val_clean["key"]), {prefix_key(x) for x in val_clean["dialogue"]}
bad_train = train_clean["key"].isin(va_k | test_keys) | train_clean["dialogue"].map(prefix_key).isin(va_p | test_prefix)
train_df = train_clean[~bad_train].reset_index(drop=True)
val_df   = val_clean[~val_clean["key"].isin(test_keys)].reset_index(drop=True)
val_eval = (val_df.groupby("key", sort=False)
                  .agg(dialogue=("dialogue", "first"), refs=("summary", list)).reset_index(drop=True))
print(f"train {len(train_df)} rows | validation {len(val_df)} rows | {len(val_eval)} validation dialogues")
assert len(train_df) == 12325 and len(val_eval) == 492, "split differs from the original run"

class DialogDS(Dataset):
    def __init__(self, df): self.d, self.s = df["dialogue"].tolist(), df["summary"].tolist()
    def __len__(self): return len(self.d)
    def __getitem__(self, i):
        x = tok(self.d[i], max_length=MAX_IN, truncation=True)
        y = tok(text_target=self.s[i], max_length=MAX_OUT, truncation=True)
        return {"input_ids": x["input_ids"], "attention_mask": x["attention_mask"], "labels": y["input_ids"]}
collator = DataCollatorForSeq2Seq(tok, model=None, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8)

@torch.no_grad()
def generate_summaries(model, dialogues, bs=32):
    model.eval(); order = sorted(range(len(dialogues)), key=lambda i: len(dialogues[i])); preds = [None] * len(dialogues)
    for b in range(0, len(order), bs):
        ids = order[b:b + bs]
        enc = tok([dialogues[i] for i in ids], max_length=MAX_IN, truncation=True, padding=True, return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model.generate(**enc, **GEN_KW)
        for i, t in zip(ids, tok.batch_decode(out, skip_special_tokens=True)): preds[i] = t.strip()
    return preds
def rouge_scores(p, r):
    s = rouge.compute(predictions=p, references=r, use_stemmer=True)
    return {k: round(s[k] * 100, 2) for k in ["rouge1", "rouge2", "rougeL"]}

# --- train config A, keep the best epoch by validation ROUGE-L (as Section 6) -----------
set_seed(SEED)
ckpt = f"{OUT_DIR}/ckpt_{CFG['name']}"
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)
loader = DataLoader(DialogDS(train_df), batch_size=CFG["bs"], shuffle=True, collate_fn=collator)
opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=0.01)
total = len(loader) * CFG["epochs"]
sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
scaler = torch.amp.GradScaler("cuda")
best, t0 = None, time.time()
for epoch in range(1, CFG["epochs"] + 1):
    model.train(); losses = []
    for batch in tqdm(loader, desc=f"epoch {epoch}/{CFG['epochs']}", leave=False):
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"]).logits
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), batch["labels"].reshape(-1), ignore_index=-100)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
    scores = rouge_scores(generate_summaries(model, val_eval["dialogue"].tolist()), val_eval["refs"].tolist())
    print(f"epoch {epoch}: train loss {np.mean(losses):.3f} | R1 {scores['rouge1']} R2 {scores['rouge2']} RL {scores['rougeL']}")
    if best is None or scores["rougeL"] > best["rougeL"]:
        best = {"epoch": epoch, **scores}; model.save_pretrained(ckpt); tok.save_pretrained(ckpt)
print(f"Best epoch {best['epoch']} | ROUGE-L {best['rougeL']} (original run: 40.45) | {(time.time() - t0) / 60:.1f} min")
del model, opt; torch.cuda.empty_cache()
RESULTS, best_name = {CFG["name"]: {"ckpt": ckpt}}, CFG["name"]
final = pd.DataFrame({f"Fine-tuned BART ({best_name})": {**{k: best[k] for k in ("rouge1", "rouge2", "rougeL")}, "best epoch": best["epoch"]}}).T

# --- export: weights, config, generation settings, tokenizer -----------------------------
EXPORT_DIR = "export/model"
shutil.rmtree("export", ignore_errors=True); os.makedirs(EXPORT_DIR, exist_ok=True)
export_model = AutoModelForSeq2SeqLM.from_pretrained(ckpt).float().eval()
export_tok   = AutoTokenizer.from_pretrained(ckpt)
export_model.generation_config.update(**GEN_KW)
export_model.save_pretrained(EXPORT_DIR); export_tok.save_pretrained(EXPORT_DIR)

@torch.no_grad()
def notebook_predict(model, tokenizer, text, dev="cpu"):
    model = model.to(dev)
    enc = tokenizer(clean_text(text), max_length=MAX_IN, truncation=True, return_tensors="pt").to(dev)
    seq = model.generate(**enc, **GEN_KW)[0]
    logits = model(**enc, decoder_input_ids=seq[None, :-1]).logits[0].float()
    target = seq[1:]
    token_lp = torch.log_softmax(logits, -1).gather(-1, target[:, None]).squeeze(-1)
    keep = (target != tokenizer.pad_token_id) & (target != tokenizer.bos_token_id)
    token_lp = token_lp[keep]
    return {"summary": tokenizer.decode(seq, skip_special_tokens=True).strip(),
            "confidence": float(token_lp.mean().exp()), "min_token_prob": float(token_lp.exp().min()),
            "seq_logprob": float(token_lp.sum()), "n_tokens": int(keep.sum())}

# parity reference: three validation dialogues on CPU, float32
parity = []
for i in [0, 1, 2]:
    d = val_eval["dialogue"].iloc[i]; r = notebook_predict(export_model, export_tok, d, dev="cpu")
    parity.append({"id": f"val_eval[{i}]", "dialogue": d, **r})
    print(f"[{i}] conf={r['confidence']:.4f} min={r['min_token_prob']:.4f} logp={r['seq_logprob']:.3f} | {r['summary']}")
json.dump({"device": "cpu", "dtype": "float32", "torch": torch.__version__, "transformers": transformers.__version__,
           "cases": parity}, open(f"{EXPORT_DIR}/parity_reference.json", "w"), indent=1)

# confidence on all validation dialogues (GPU, float32): bands + correlation with ROUGE-L
gpu_model = AutoModelForSeq2SeqLM.from_pretrained(ckpt).float().eval().to(device)
val_conf, val_pred = [], []
for d in tqdm(val_eval["dialogue"], desc="validation confidence"):
    r = notebook_predict(gpu_model, export_tok, d, dev=device); val_conf.append(r["confidence"]); val_pred.append(r["summary"])
per_rl = rouge.compute(predictions=val_pred, references=val_eval["refs"].tolist(), use_stemmer=True, use_aggregator=False)["rougeL"]
rho = pd.Series(val_conf).corr(pd.Series(per_rl), method="spearman")
q = np.percentile(val_conf, [10, 25, 50, 75, 90]).round(4).tolist()
print(f"Validation confidence percentiles (10/25/50/75/90): {q}")
print(f"Spearman correlation between confidence and per-dialogue ROUGE-L: {rho:.3f}")
del gpu_model; torch.cuda.empty_cache()

json.dump({
    "task": "abstractive dialogue summarisation (DialogSum style)", "base_model": MODEL_NAME, "selected_run": best_name,
    "labels": None,
    "preprocessing": {"whitespace": "collapse all whitespace to single spaces, strip",
                      "speaker_tags": "#Person1#, #Person2#, ... as in DialogSum", "min_dialogue_words": 10, "max_input_tokens": MAX_IN},
    "generation": GEN_KW,
    "confidence": {"definition": "geometric mean of per-token probabilities of the generated summary "
                                 "(teacher-forced re-scoring, raw softmax, forced <s> excluded)",
                   "validation_percentiles": dict(zip(["p10", "p25", "p50", "p75", "p90"], q)),
                   "spearman_with_rougeL": None if pd.isna(rho) else round(float(rho), 3)},
    "validation_metrics": {k: float(v) for k, v in final.iloc[0].items()},
    "trained_with": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "python": platform.python_version(), "seed": SEED},
    "exported_at": datetime.datetime.now().isoformat(timespec="seconds"),
}, open(f"{EXPORT_DIR}/inference_config.json", "w"), indent=1)

for fn in sorted(os.listdir(EXPORT_DIR)):
    print(f"{fn:28s} {os.path.getsize(os.path.join(EXPORT_DIR, fn)) / 1e6:8.2f} MB")
shutil.make_archive("dialogue_summariser_model", "zip", "export")
print("Archive:", round(os.path.getsize("dialogue_summariser_model.zip") / 1e6), "MB")
from google.colab import files
files.download("dialogue_summariser_model.zip")
