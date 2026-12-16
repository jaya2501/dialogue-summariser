"""Inference module: everything between "text from the browser" and "summary + confidence".

The Flask app never touches torch or the tokenizer directly; it calls Summariser.predict().
This keeps the model logic testable without a web server (see scripts/evidence.py, tests/).
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

TAG_RE = re.compile(r"#Person\s?(\d)#")                       # model sometimes writes "#Person 1#"
LINE_RE = re.compile(r"^\s*([A-Za-z][\w .'\-]{0,30}?)\s*:\s*(.+)$")
MAX_CHARS = 20_000
MAX_SPEAKERS = 9

# Same rough factual check as notebook Section 8: names/numbers in the summary absent from the dialogue.
STOP = {"the", "a", "an", "he", "she", "they", "it", "this", "that", "there", "his", "her", "their", "its",
        "and", "but", "as", "in", "on", "at", "after", "then", "both", "also", "we", "you", "i", "when",
        "what", "who", "how", "why", "if", "so", "to", "for", "of", "with"}

PURPOSE = ("This tool writes a short draft summary of an everyday English conversation between two or a few "
           "people, in the style of the DialogSum dataset it was trained on. It can leave things out or state "
           "details that were never said, so read it against the conversation before relying on it. The "
           "confidence shows how sure the model is of its own wording, not whether the summary is correct. "
           "It is not for medical, legal, HR or other decisions about people.")


class InputError(ValueError):
    """A problem with the user's input. The message is safe to show in the browser."""


def clean_text(s: str) -> str:
    """Identical to the notebook's clean_text (Section 2)."""
    return re.sub(r"\s+", " ", s).strip()


@dataclass
class Prediction:
    summary: str
    confidence: float          # geometric-mean token probability, 0..1
    ci_low: float              # 95% bootstrap interval for the confidence (resampling summary tokens)
    ci_high: float
    min_token_prob: float
    seq_logprob: float
    n_tokens: int
    band: str                  # where the confidence sits among validation summaries
    seconds: float
    input_tokens: int
    truncated: bool
    speakers: dict = field(default_factory=dict)       # {"#Person1#": "Maya", ...} if names were mapped
    unsupported: list = field(default_factory=list)    # names/numbers not found in the dialogue
    model_summary: str = ""                            # raw output with #PersonN# tags

    def to_dict(self):
        return asdict(self)


class Summariser:
    def __init__(self, model_dir: str | Path = "model", device: str = "cpu"):
        self.dir = Path(model_dir)
        if not (self.dir / "config.json").exists():
            raise FileNotFoundError(
                f"No exported model in '{self.dir}'. Unzip dialogue_summariser_model.zip from Colab "
                f"so that '{self.dir}/model.safetensors' exists.")
        cfg_path = self.dir / "inference_config.json"
        self.cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        pre = self.cfg.get("preprocessing", {})
        self.max_in = int(pre.get("max_input_tokens", 512))
        self.min_words = int(pre.get("min_dialogue_words", 10))
        self.gen_kw = self.cfg.get("generation") or dict(num_beams=4, max_new_tokens=88,
                                                         no_repeat_ngram_size=3, early_stopping=True)
        self.pct = self.cfg.get("confidence", {}).get("validation_percentiles")
        self.device = torch.device(device)
        self.tok = AutoTokenizer.from_pretrained(self.dir)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.dir, dtype=torch.float32).to(self.device).eval()

    # ---------------------------------------------------------------- input handling
    def prepare(self, text) -> tuple[str, dict]:
        """Validate raw text and return (model-ready dialogue, speaker map). Raises InputError."""
        if not isinstance(text, str) or not text.strip():
            raise InputError("The input is empty. Paste a conversation or upload a .txt file.")
        if len(text) > MAX_CHARS:
            raise InputError(f"The input is {len(text):,} characters; the limit is {MAX_CHARS:,}. "
                             "This model is built for short conversations.")
        if "\x00" in text:
            raise InputError("The file does not contain readable text.")

        speakers = {}
        if TAG_RE.search(text):                                # already in DialogSum format
            dialogue = clean_text(TAG_RE.sub(lambda m: f"#Person{m.group(1)}#", text))
            n_turns = len(re.findall(r"#Person\d#:", dialogue))
        else:                                                  # "Name: utterance" lines -> #PersonN#
            turns, names = [], {}
            for line in text.splitlines():
                m = LINE_RE.match(line)
                if m:
                    name = m.group(1).strip()
                    if name not in names:
                        if len(names) == MAX_SPEAKERS:
                            raise InputError(f"More than {MAX_SPEAKERS} speakers found. "
                                             "The model was trained on conversations with two or three people.")
                        names[name] = f"#Person{len(names) + 1}#"
                    turns.append(f"{names[name]}: {m.group(2).strip()}")
                elif line.strip() and turns:
                    turns[-1] += " " + line.strip()            # continuation of the previous turn
            n_turns = len(turns)
            dialogue = clean_text(" ".join(turns))
            speakers = {tag: name for name, tag in names.items()}

        if n_turns < 2:
            raise InputError("This does not look like a conversation. Put each turn on its own line as "
                             "'Name: what they said' (at least two turns), or use #Person1#: / #Person2#: tags.")
        n_words = len(dialogue.split())
        if n_words < self.min_words:
            raise InputError(f"The conversation is too short ({n_words} words). The model was trained on "
                             f"dialogues of at least {self.min_words} words.")
        return dialogue, speakers

    # ---------------------------------------------------------------- the model
    @torch.no_grad()
    def _generate_and_score(self, dialogue: str):
        enc = self.tok(dialogue, max_length=self.max_in, truncation=True, return_tensors="pt").to(self.device)
        n_in = len(self.tok(dialogue)["input_ids"])
        seq = self.model.generate(**enc, **self.gen_kw)[0]
        logits = self.model(**enc, decoder_input_ids=seq[None, :-1]).logits[0].float()
        target = seq[1:]
        token_lp = torch.log_softmax(logits, -1).gather(-1, target[:, None]).squeeze(-1)
        keep = (target != self.tok.pad_token_id) & (target != self.tok.bos_token_id)
        token_lp = token_lp[keep]
        return (self.tok.decode(seq, skip_special_tokens=True).strip(), token_lp, n_in)

    def _band(self, c: float) -> str:
        if not self.pct:
            return "not calibrated"
        if c < self.pct["p25"]:
            return "low: lower than 3 in 4 validation summaries, check it carefully"
        if c > self.pct["p75"]:
            return "high: higher than 3 in 4 validation summaries"
        return "typical: in the middle half of validation summaries"

    def predict(self, text) -> Prediction:
        dialogue, speakers = self.prepare(text)
        t0 = time.perf_counter()
        raw, token_lp, n_in = self._generate_and_score(dialogue)
        secs = time.perf_counter() - t0

        raw = TAG_RE.sub(lambda m: f"#Person{m.group(1)}#", raw)
        shown = raw
        for tag, name in speakers.items():
            shown = shown.replace(tag, name)
        conf = float(token_lp.mean().exp())
        ci_low, ci_high = bootstrap_ci(token_lp.cpu().numpy())
        return Prediction(
            summary=shown, model_summary=raw, confidence=conf, ci_low=ci_low, ci_high=ci_high,
            min_token_prob=float(token_lp.exp().min()), seq_logprob=float(token_lp.sum()),
            n_tokens=int(token_lp.numel()), band=self._band(conf), seconds=secs,
            input_tokens=n_in, truncated=n_in > self.max_in, speakers=speakers,
            unsupported=unsupported(raw, dialogue + " " + " ".join(speakers.values())),
        )


def unsupported(summary: str, dialogue: str) -> list[str]:
    src = set(re.findall(r"[a-z0-9']+", dialogue.lower()))
    s = TAG_RE.sub(" ", summary)
    toks = re.findall(r"\b(?:\d+|[A-Z][a-z]+)\b", s)
    out = [t for t in toks if t.lower() not in STOP and t.lower() not in src]
    return list(dict.fromkeys(out))


def bootstrap_ci(token_logprobs, n_boot: int = 2000, level: float = 0.95, seed: int = 0):
    """95% bootstrap interval for the geometric-mean token probability.

    Resamples the summary's token log-probabilities with replacement. It describes how stable the
    average is across tokens; it is not an interval for whether the summary is correct.
    """
    lp = np.asarray(token_logprobs, dtype=np.float64)
    if lp.size < 2:
        v = float(np.exp(lp.mean())) if lp.size else 0.0
        return v, v
    rng = np.random.default_rng(seed)
    means = lp[rng.integers(0, lp.size, size=(n_boot, lp.size))].mean(axis=1)
    lo, hi = np.percentile(np.exp(means), [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def rouge_l(prediction: str, reference: str) -> float:
    """ROUGE-L F1 (longest common subsequence of lower-cased words, no stemming), 0..100."""
    tok = lambda t: re.findall(r"[a-z0-9#]+", t.lower())
    a, b = tok(prediction), tok(reference)
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(a), lcs / len(b)
    return round(200 * p * r / (p + r), 2)
