"""Last step of the workflow: check that the API deployed on Render works with the new versions.

    python scripts/smoke_test.py https://aichetou-ba-tag-api.onrender.com ml-v2 dl-v2

Waits until the new versions appear in GET /models (Render needs a few minutes to redeploy,
and a free instance must wake up), then sends a prediction to each of them.
Exit code 1 if something is wrong: the workflow run is then shown in red.
"""
import json
import sys
import time
import urllib.request

TIMEOUT_MIN = 15


def call(url, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.loads(r.read())


def main(base, expected):
    base = base.rstrip("/")
    deadline = time.time() + TIMEOUT_MIN * 60
    while True:
        try:
            ids = {m["id"] for m in call(f"{base}/models")}
            missing = [v for v in expected if v not in ids]
            if not missing:
                break
            print(f"waiting for the new deployment, missing: {missing}")
        except Exception as e:  # API asleep or restarting
            print(f"API not ready yet ({e})")
        if time.time() > deadline:
            sys.exit(f"FAILED: new versions not online after {TIMEOUT_MIN} minutes")
        time.sleep(20)

    for version in expected:
        r = call(f"{base}/predict", {"titles": ["How to parse JSON in python"], "model": version})
        top = r["results"][0]["predictions"][0]
        assert r["model"] == version, r
        assert len(r["results"][0]["predictions"]) == 3, r
        print(f"OK {version}: '{top['tag']}' ({top['probability']})")
    print("Smoke test passed: the API in production answers with the new versions")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
