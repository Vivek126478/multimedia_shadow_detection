# src/utils/metrics.py
import time
import json
from pathlib import Path

LOG_FILE = Path("results/logs.json")

def timeit(func):
    def wrapper(*args, **kwargs):
        t0 = time.time()
        out = func(*args, **kwargs)
        t1 = time.time()
        return out, t1 - t0
    return wrapper

def log_run(image_name, stats):
    record = {
        "image": str(image_name),
        "stats": stats
    }
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(record) + "\n")
