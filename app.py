"""Flask interface for a classroom demonstration using anonymous dataset labels."""

import json
import os
import re
from pathlib import Path

from flask import Flask, render_template, request

from predictor import SUBJECTS, probabilities

app = Flask(__name__, static_folder="public", static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 8192
MODEL = json.loads(Path(__file__).with_name("model.json").read_text())
EXAMPLE = {"math": "72", "reading": "84", "writing": "78"}


@app.get("/health")
def health():
    return {"status": "ok", "commit": os.getenv("VERCEL_GIT_COMMIT_SHA", "local")}


@app.route("/", methods=["GET", "POST"])
def index():
    example = request.method == "GET"
    values = EXAMPLE if example else {key: request.form.get(key, "").strip() for key in SUBJECTS}
    invalid = [key for key, value in values.items()
               if not re.fullmatch(r"[0-9]{1,3}", value) or int(value) > 100]
    distribution = {}
    if not invalid:
        distribution = probabilities(MODEL, [int(values[k]) for k in SUBJECTS])
    return render_template(
        "index.html", values=values, invalid=invalid, example=example,
        distribution=distribution, winner=max(distribution, key=distribution.get, default=None),
        metrics=MODEL["metrics"],
    ), 400 if invalid else 200


if __name__ == "__main__":
    app.run()
