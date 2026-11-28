"""Flask backend. Run: python app.py  ->  http://127.0.0.1:5000"""
import base64
import math
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from core.content import METHODS
from core.enhance import DEFAULTS, LIMITS, enhance
from core.metrics import full_reference, no_reference

MAX_SIDE = 1280

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024


def read_image(field):
    file = request.files.get(field)
    if file is None or not file.filename:
        return None
    data = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise ValueError(f"'{field}' is not a readable image (use JPG or PNG).")
    return img


def limit_size(img):
    scale = MAX_SIDE / max(img.shape[:2])
    if scale >= 1:
        return img
    size = (max(round(img.shape[1] * scale), 1), max(round(img.shape[0] * scale), 1))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def to_data_url(img):
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Could not encode image")
    return "data:image/png;base64," + base64.b64encode(buf).decode()


def histogram(img):
    """Per-channel pixel counts in 64 bins, returned in R, G, B order."""
    return {name: np.histogram(img[..., i], bins=64, range=(0, 256))[0].tolist()
            for name, i in (("r", 2), ("g", 1), ("b", 0))}


def read_params():
    params = {}
    for key, default in DEFAULTS.items():
        try:
            value = float(request.form.get(key, default))
        except ValueError:
            raise ValueError(f"'{key}' must be a number.")
        if not math.isfinite(value):
            raise ValueError(f"'{key}' must be a finite number.")
        low, high = LIMITS[key]
        params[key] = min(max(value, low), high)
    return params


SAMPLES = Path(__file__).parent / "samples"
SAMPLE_FILES = {"synthetic_underwater.png", "synthetic_reference.png"}


@lru_cache(maxsize=1)
def demo_stages():
    """Default pipeline run on the bundled synthetic image."""
    img = cv2.imread(str(SAMPLES / "synthetic_underwater.png"))
    if img is None:
        raise RuntimeError("Sample image missing. Run: python make_sample.py")
    return [("Input", img)] + enhance(img)


@app.context_processor
def shared():
    return {"methods": METHODS}


@app.get("/")
def home():
    return render_template("home.html")


@app.get("/studio")
def studio():
    return render_template("studio.html")


@app.get("/methods")
def method_list():
    return render_template("methods.html")


@app.get("/methods/<slug>")
def method_detail(slug):
    for i, method in enumerate(METHODS):
        if method["slug"] == slug:
            stages = demo_stages()
            return render_template(
                "method.html", m=method, number=i + 1,
                before=to_data_url(stages[method["stage"]][1]),
                after=to_data_url(stages[method["stage"] + 1][1]),
                previous=METHODS[i - 1] if i else None,
                following=METHODS[i + 1] if i + 1 < len(METHODS) else None)
    abort(404)


@app.get("/gallery")
def gallery():
    stages = demo_stages()
    return render_template("gallery.html",
                           items=[(n, to_data_url(s)) for n, s in stages])


@app.get("/about")
def about():
    return render_template("about.html")


@app.get("/samples/<name>")
def sample(name):
    if name not in SAMPLE_FILES:
        abort(404)
    return send_from_directory(SAMPLES, name)


@app.errorhandler(404)
def not_found(_):
    return render_template("404.html"), 404


@app.post("/api/enhance")
def api_enhance():
    try:
        img = read_image("image")
        if img is None:
            return jsonify(error="Please choose an image first."), 400
        ref = read_image("reference")
        params = read_params()
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    img = limit_size(img)
    if min(img.shape[:2]) < 32:
        return jsonify(error="Image is too small (minimum 32 px per side)."), 400

    start = time.perf_counter()
    stages = enhance(img, **params)
    elapsed = (time.perf_counter() - start) * 1000
    result = stages[-1][1]

    before, after = no_reference(img), no_reference(result)
    if ref is not None:
        before.update(full_reference(img, ref))
        after.update(full_reference(result, ref))

    return jsonify(
        original=to_data_url(img),
        enhanced=to_data_url(result),
        stages=[{"name": n, "image": to_data_url(s)} for n, s in stages],
        metrics={"before": before, "after": after},
        histograms={"before": histogram(img), "after": histogram(result)},
        time_ms=round(elapsed),
    )


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Upload is larger than 12 MB."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
