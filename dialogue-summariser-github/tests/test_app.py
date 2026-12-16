"""pytest -q   (needs the exported model in ./model)"""
import io
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "model"))
pytestmark = pytest.mark.skipif(not (MODEL_DIR / "config.json").exists(), reason="exported model not found")


@pytest.fixture(scope="module")
def client():
    os.environ["MODEL_DIR"] = str(MODEL_DIR)
    from app import app
    return app.test_client()


@pytest.fixture(scope="module")
def summariser(client):
    from app import summariser
    return summariser


def test_health(client):
    assert client.get("/health").get_json()["status"] == "ok"


def test_parity_with_notebook(summariser):
    ref = json.loads((MODEL_DIR / "parity_reference.json").read_text())
    for case in ref["cases"]:
        r = summariser.predict(case["dialogue"])
        assert r.model_summary == case["summary"]
        for k in ("confidence", "min_token_prob", "seq_logprob"):
            assert round(getattr(r, k), 3) == round(case[k], 3), (case["id"], k)


def test_result_page_shows_summary_confidence_purpose(client):
    text = (ROOT / "examples/unseen/2_flatmates_dishes.txt").read_text()
    html = client.post("/summarise", data={"dialogue": text}).get_data(as_text=True)
    assert "Confidence" in html and "What this system is for" in html and 'class="summary"' in html


def test_speaker_names_are_mapped(summariser):
    dialogue, speakers = summariser.prepare("Maya: Are you coming on Saturday to the party?\nTom: I can't, my shift moved to the weekend.")
    assert dialogue.startswith("#Person1#: Are you") and speakers == {"#Person1#": "Maya", "#Person2#": "Tom"}


@pytest.mark.parametrize("data", [
    {"dialogue": ""},
    {"dialogue": "   "},
    {"dialogue": "Anna: Hi!\nBen: Hello."},
    {"dialogue": "Just a sentence of prose with no speakers in it at all, which is not a dialogue."},
    {"file": (io.BytesIO(b"%PDF-1.4"), "report.pdf")},
    {"file": (io.BytesIO(b"\xff\xfe\x00bad"), "notes.txt")},
])
def test_invalid_inputs_return_message_not_crash(client, data):
    r = client.post("/summarise", data=data, content_type="multipart/form-data")
    assert r.status_code == 400 and 'role="alert"' in r.get_data(as_text=True)


def test_oversized_upload(client):
    r = client.post("/summarise", data={"file": (io.BytesIO(b"A: hi\n" * 30000), "big.txt")},
                    content_type="multipart/form-data")
    assert r.status_code == 413


def test_api(client):
    assert client.post("/api/summarise", json={"dialogue": ""}).status_code == 400
    text = (ROOT / "examples/unseen/3_headphones_return.txt").read_text()
    j = client.post("/api/summarise", json={"dialogue": text}).get_json()
    assert 0 < j["confidence"] <= 1 and j["summary"]


def test_confidence_interval_and_samples(client):
    text = (ROOT / "examples/unseen/2_flatmates_dishes.txt").read_text()
    j = client.post("/api/summarise", json={"dialogue": text, "reference": "Sam and Jordan agree a rota."}).get_json()
    assert 0 <= j["ci_low"] <= j["confidence"] <= j["ci_high"] <= 1
    assert 0 <= j["rouge_l"] <= 100
    samples = client.get("/api/samples").get_json()
    assert len(samples) == 10 and all(s["id"].startswith("dev_") for s in samples)
