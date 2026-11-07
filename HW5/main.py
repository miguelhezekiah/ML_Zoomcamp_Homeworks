"""
ML Zoomcamp 2026 - Homework 5: Deploying Machine Learning Models

Self-contained: put this file in one folder together with the homework files
(pipeline.bin, uv.lock, Dockerfile). It imports nothing from the course repo.

Offline questions (Q1, Q2, Q3, Q5):
    python hw05.py

Q4 - start the API in another terminal, then:
    uvicorn predict:app --host 0.0.0.0 --port 9696
    python hw05.py q4

Q6 - build and run the container in another terminal, then:
    docker build -t zoomcamp-model:2026-hw5 .
    docker run --rm -p 9696:9696 zoomcamp-model:2026-hw5
    python hw05.py q6
"""
import json
import pickle
import re
import subprocess
import sys
import urllib.request

MODEL_FILE = "pipeline.bin"
LOCK_FILE = "uv.lock"
DOCKERFILE = "Dockerfile"
URL = "http://localhost:9696"

LEAD_Q3 = {
    "lead_source": "paid_ads",
    "industry": "technology",
    "employment_status": "employed",
    "location": "north_america",
    "number_of_courses_viewed": 2,
    "annual_income": 79276.0,
    "interaction_count": 4,
    "lead_score": 0.41,
}

LEAD_Q4 = {
    "lead_source": "organic_search",
    "industry": "technology",
    "employment_status": "employed",
    "location": "europe",
    "number_of_courses_viewed": 4,
    "annual_income": 80304.0,
    "interaction_count": 7,
    "lead_score": 0.74,
}


def q1():
    # Setup check only (not graded): note your uv version
    out = subprocess.run(["uv", "--version"], capture_output=True, text=True)
    print("Q1 uv version:", out.stdout.strip())


def q2():
    # Scikit-Learn version pinned in uv.lock
    with open(LOCK_FILE) as f:
        lock = f.read()
    match = re.search(r'name = "scikit-learn"\s+version = "([^"]+)"', lock)
    print("Q2 scikit-learn version:", match.group(1))


def q3():
    # Load the pickled pipeline and score the first lead.
    # The pipeline takes a list of dicts, so no extra helper code is needed.
    with open(MODEL_FILE, "rb") as f_in:
        pipeline = pickle.load(f_in)

    prob = pipeline.predict_proba([LEAD_Q3])[0, 1]
    print("Q3 probability of conversion:", round(float(prob), 3))


def q5():
    # Base image declared in the Dockerfile (first FROM line)
    with open(DOCKERFILE) as f:
        first_from = next(line for line in f if line.startswith("FROM"))
    image = first_from.split()[1].split("@")[0]
    print("Q5 base image:", image)


def request(url, data=None):
    if data is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(
            url,
            data=json.dumps(data).encode(),
            headers={"Content-Type": "application/json"},
        )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def q4_or_q6(label):
    # Same request for Q4 (local uvicorn server) and Q6 (docker container)
    print(label, "health:", request(f"{URL}/health"))
    result = request(f"{URL}/predict", LEAD_Q4)
    print(label, "response:", result)
    print(label, "conversion_probability:",
          round(result["conversion_probability"], 3))


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "offline"
    if arg in ("q4", "q6"):
        q4_or_q6(arg.upper())
    else:
        q1()
        q2()
        q3()
        q5()