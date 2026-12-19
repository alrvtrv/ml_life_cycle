import os
import json
import tempfile
import joblib
import numpy as np
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier

_tmp = tempfile.mkdtemp()
os.environ["MODEL_PATH"] = os.path.join(_tmp, "test_rf.joblib")
os.environ["FEATURES_PATH"] = os.path.join(_tmp, "test_features.json")
os.environ["MODEL_VERSION"] = "test"

# create a tiny model so tests don't need the real artifact
clf = RandomForestClassifier(n_estimators=2, max_depth=2, random_state=0)
clf.fit(np.array([[0, 0], [1, 1]]), [0, 1])
joblib.dump(clf, os.environ["MODEL_PATH"])
with open(os.environ["FEATURES_PATH"], "w") as f:
    json.dump(["a", "b"], f)

from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_version():
    r = client.get("/version")
    assert r.status_code == 200
    assert r.json()["model_version"] == "test"


def test_predict_ok():
    r = client.post("/predict", json={"features": {"a": 1.0, "b": 0.0}})
    assert r.status_code == 200
    body = r.json()
    assert "fraud_probability" in body
    assert "request_id" in body
    assert 0.0 <= body["fraud_probability"] <= 1.0


def test_predict_empty():
    r = client.post("/predict", json={"features": {}})
    assert r.status_code == 400


def test_predict_malformed():
    r = client.post("/predict", json={"features": {"a": "not-a-number"}})
    assert r.status_code in (400, 422)