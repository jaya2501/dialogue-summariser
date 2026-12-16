# =====================================================================================
# 9. Export for deployment (Milestone 3)
# Paste this as the last code cell of Dialogue_summarization.ipynb and run it after
# Section 8. It uses objects the notebook already defines: RESULTS, best_name, tok,
# clean_text, MAX_IN, GEN_KW, MODEL_NAME, SEED, val_eval, final, rouge, device.
# =====================================================================================
import os, json, shutil, platform, datetime
import numpy as np, torch, transformers
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

EXPORT_DIR = "export/model"
shutil.rmtree("export", ignore_errors=True)
os.makedirs(EXPORT_DIR, exist_ok=True)

best_ckpt = RESULTS[best_name]["ckpt"]                       # e.g. outputs/ckpt_A_lr5e-5
print("Exporting checkpoint:", best_ckpt)

# --- 9.1 Weights, model configuration, generation settings and tokenizer -------------
# The model is saved in float32, which is what the Flask app runs on a laptop CPU.
export_model = AutoModelForSeq2SeqLM.from_pretrained(best_ckpt).float().eval()
export_tok   = AutoTokenizer.from_pretrained(best_ckpt)
export_model.generation_config.update(**GEN_KW)              # decoding settings travel with the weights
export_model.save_pretrained(EXPORT_DIR)                     # config.json, generation_config.json, model.safetensors
export_tok.save_pretrained(EXPORT_DIR)                       # vocab.json, merges.txt, tokenizer.json, special tokens


# --- 9.2 Confidence: the same definition the app uses --------------------------------
# A summariser has no class probabilities. Its confidence is the geometric mean of the
# probabilities the model gives to each token of its own summary (teacher-forced
# re-scoring of the beam-search output, raw softmax, the forced <s> token excluded).
@torch.no_grad()
def notebook_predict(model, tokenizer, text, dev="cpu"):
    model = model.to(dev)
    enc = tokenizer(clean_text(text), max_length=MAX_IN, truncation=True, return_tensors="pt").to(dev)
    seq = model.generate(**enc, **GEN_KW)[0]                                  # [</s>, <s>, ..., </s>]
    logits = model(**enc, decoder_input_ids=seq[None, :-1]).logits[0].float()
    target = seq[1:]
    token_lp = torch.log_softmax(logits, -1).gather(-1, target[:, None]).squeeze(-1)
    keep = (target != tokenizer.pad_token_id) & (target != tokenizer.bos_token_id)
    token_lp = token_lp[keep]
    return {
        "summary":        tokenizer.decode(seq, skip_special_tokens=True).strip(),
        "confidence":     float(token_lp.mean().exp()),
        "min_token_prob": float(token_lp.exp().min()),
        "seq_logprob":    float(token_lp.sum()),
        "n_tokens":       int(keep.sum()),
    }

# --- 9.3 Parity reference: three validation dialogues, scored on CPU in float32 -------
PARITY_IDX = [0, 1, 2]
parity = []
for i in PARITY_IDX:
    d = val_eval["dialogue"].iloc[i]
    r = notebook_predict(export_model, export_tok, d, dev="cpu")
    parity.append({"id": f"val_eval[{i}]", "dialogue": d, **r})
    print(f"[{i}] conf={r['confidence']:.4f} min={r['min_token_prob']:.4f} logp={r['seq_logprob']:.3f} | {r['summary']}")
with open(f"{EXPORT_DIR}/parity_reference.json", "w") as f:
    json.dump({"device": "cpu", "dtype": "float32", "torch": torch.__version__,
               "transformers": transformers.__version__, "cases": parity}, f, indent=1)

# --- 9.4 Confidence on the whole validation set (GPU, float32): bands + honesty check -
gpu_model = AutoModelForSeq2SeqLM.from_pretrained(best_ckpt).float().eval().to(device)
val_conf, val_pred = [], []
for d in tqdm(val_eval["dialogue"], desc="validation confidence"):
    r = notebook_predict(gpu_model, export_tok, d, dev=device)
    val_conf.append(r["confidence"]); val_pred.append(r["summary"])
per_rl = rouge.compute(predictions=val_pred, references=val_eval["refs"].tolist(),
                       use_stemmer=True, use_aggregator=False)["rougeL"]
rho = pd.Series(val_conf).corr(pd.Series(per_rl), method="spearman")
q = np.percentile(val_conf, [10, 25, 50, 75, 90]).round(4).tolist()
print(f"Validation confidence percentiles (10/25/50/75/90): {q}")
print(f"Spearman correlation between confidence and per-dialogue ROUGE-L: {rho:.3f}")
del gpu_model; torch.cuda.empty_cache()

# --- 9.5 Inference configuration: everything the app needs besides the weights -------
best_row = final.loc[[i for i in final.index if i.startswith("Fine-tuned")][0]]
inference_config = {
    "task": "abstractive dialogue summarisation (DialogSum style)",
    "base_model": MODEL_NAME,
    "selected_run": best_name,
    "labels": None,   # not a classifier: the output vocabulary is defined by the tokenizer files
    "preprocessing": {"whitespace": "collapse all whitespace to single spaces, strip",
                      "speaker_tags": "#Person1#, #Person2#, ... as in DialogSum",
                      "min_dialogue_words": 10, "max_input_tokens": MAX_IN},
    "generation": GEN_KW,
    "confidence": {"definition": "geometric mean of per-token probabilities of the generated summary "
                                 "(teacher-forced re-scoring, raw softmax, forced <s> excluded)",
                   "validation_percentiles": dict(zip(["p10", "p25", "p50", "p75", "p90"], q)),
                   "spearman_with_rougeL": None if pd.isna(rho) else round(float(rho), 3)},
    "validation_metrics": {k: (None if pd.isna(v) else float(v)) for k, v in best_row.items()},
    "trained_with": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "python": platform.python_version(), "seed": SEED},
    "exported_at": datetime.datetime.now().isoformat(timespec="seconds"),
}
with open(f"{EXPORT_DIR}/inference_config.json", "w") as f:
    json.dump(inference_config, f, indent=1)

# --- 9.6 Inventory and download --------------------------------------------------------
for fn in sorted(os.listdir(EXPORT_DIR)):
    print(f"{fn:28s} {os.path.getsize(os.path.join(EXPORT_DIR, fn)) / 1e6:8.2f} MB")
shutil.make_archive("dialogue_summariser_model", "zip", "export")     # zip contains model/...
print("Archive:", os.path.getsize("dialogue_summariser_model.zip") / 1e6, "MB")
try:
    from google.colab import files
    files.download("dialogue_summariser_model.zip")
except ImportError:
    pass
