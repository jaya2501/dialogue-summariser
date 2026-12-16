"""Flask front end. Routes only: read input, call the inference module, render the result.

    GET  /               input form
    POST /summarise      form submit (textarea or .txt upload) -> result page
    POST /api/summarise  JSON {"dialogue": "..."} -> JSON result
    GET  /health         model loaded? -> JSON
"""
import logging
import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from inference import PURPOSE, InputError, Summariser

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("app")

ALLOWED_EXTENSIONS = {".txt"}
MAX_UPLOAD_BYTES = 100 * 1024

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
MODEL_DIR = os.environ.get("MODEL_DIR", str(Path(__file__).parent / "model"))
summariser = Summariser(MODEL_DIR)                    # loaded once, at start-up, not per request
log.info("Model loaded from %s", MODEL_DIR)

EXAMPLES = sorted((Path(__file__).parent / "examples" / "unseen").glob("*.txt"))


def page(status=200, **kw):
    examples = {p.stem.split("_", 1)[-1].replace("_", " "): p.read_text(encoding="utf-8") for p in EXAMPLES}
    return render_template("index.html", purpose=PURPOSE, examples=examples, **kw), status


def read_upload(f) -> str:
    ext = Path(f.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise InputError(f"'{f.filename}' is not a supported file type. Upload a plain-text .txt file "
                         "or paste the conversation into the box.")
    data = f.read()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise InputError(f"'{f.filename}' is not UTF-8 text. Save it as plain text (UTF-8) and try again.")


@app.get("/")
def index():
    return page()


@app.post("/summarise")
def summarise():
    text = request.form.get("dialogue", "")
    upload = request.files.get("file")
    try:
        if upload and upload.filename:
            text = read_upload(upload)
        result = summariser.predict(text)
    except InputError as e:
        return page(400, error=str(e), dialogue=text if isinstance(text, str) else "")
    except Exception:
        log.exception("prediction failed")
        return page(500, error="Something went wrong while summarising. The error has been logged.", dialogue=text)
    log.info("summary in %.2fs, confidence %.3f", result.seconds, result.confidence)
    return page(result=result, dialogue=text)


@app.post("/api/summarise")
def api_summarise():
    body = request.get_json(silent=True) or {}
    try:
        return jsonify(summariser.predict(body.get("dialogue", "")).to_dict() | {"purpose": PURPOSE})
    except InputError as e:
        return jsonify(error=str(e)), 400


@app.get("/health")
def health():
    return jsonify(status="ok", model_dir=MODEL_DIR, run=summariser.cfg.get("selected_run"))


@app.errorhandler(RequestEntityTooLarge)
def too_large(_):
    msg = f"The upload is larger than {MAX_UPLOAD_BYTES // 1024} KB. This model is built for short conversations."
    if request.path.startswith("/api/"):
        return jsonify(error=msg), 413
    return page(413, error=msg)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
