"""Load-test POST /search with the 32 labeled eval questions, cycled.

    uvicorn api.main:app --port 8001 &
    python scripts/loadtest.py --url http://127.0.0.1:8001 --requests 1000 --concurrency 8
"""
import argparse
import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def hit(url, q):
    body = json.dumps({"query": q, "k": 4}).encode()
    req = urllib.request.Request(f"{url}/search", data=body, headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=30) as r:
        r.read()
        status = r.status
    return status, (time.perf_counter() - t) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    ap.add_argument("--requests", type=int, default=1000)
    ap.add_argument("--concurrency", type=int, default=8)
    a = ap.parse_args()
    qs = [x["q"] for x in json.loads(Path(__file__).resolve().parents[1].joinpath("eval/questions.json").read_text())]
    batch = [qs[i % len(qs)] for i in range(a.requests)]
    for q in qs:
        hit(a.url, q)  # warm-up
    start = time.perf_counter()
    with ThreadPoolExecutor(a.concurrency) as ex:
        res = list(ex.map(lambda q: hit(a.url, q), batch))
    wall = time.perf_counter() - start
    ms = sorted(m for _, m in res)
    pct = lambda p: round(ms[min(len(ms) - 1, int(round(p / 100 * (len(ms) - 1))))], 1)
    print(json.dumps({"requests": len(ms), "non_200": sum(s != 200 for s, _ in res), "p50_ms": pct(50),
                      "p95_ms": pct(95), "p99_ms": pct(99), "mean_ms": round(statistics.mean(ms), 1),
                      "req_per_s": round(len(ms) / wall, 1)}))


if __name__ == "__main__":
    main()
