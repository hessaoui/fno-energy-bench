"""Run directory, provenance (meta.json), result files and the global index."""
import datetime as _dt
import hashlib
import json
import os
import subprocess
import sys

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def git_state():
    def g(*a):
        try:
            return subprocess.check_output(["git", "-C", REPO, *a], stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return None
    return dict(commit=g("rev-parse", "HEAD"), dirty=bool(g("status", "--porcelain")), branch=g("rev-parse", "--abbrev-ref", "HEAD"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Run:
    def __init__(self, out_root, gpu_tag, data, model, seed, quick):
        stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.git = git_state()
        sha = (self.git["commit"] or "nogit")[:7] + ("-dirty" if self.git["dirty"] else "")
        self.id = f"{stamp}_{gpu_tag}_{data}_{model}_s{seed}{'_quick' if quick else ''}_{sha}"
        self.out_root = out_root
        self.dir = os.path.join(out_root, "runs", self.id)
        os.makedirs(self.dir, exist_ok=True)
        self.meta = dict(run_id=self.id, started_utc=stamp, git=self.git, argv=sys.argv, python=sys.version.split()[0])
        self.log_path = os.path.join(self.dir, "log.txt")

    def log(self, msg):
        msg = str(msg)
        print(msg, flush=True)
        with open(self.log_path, "a") as f:
            f.write(msg + "\n")

    def save_table(self, name, df, index=False):
        df = df if isinstance(df, pd.DataFrame) else pd.DataFrame(df)
        df.to_csv(os.path.join(self.dir, f"{name}.csv"), index=index)

    def save_meta(self, **extra):
        self.meta.update(extra)
        with open(os.path.join(self.dir, "meta.json"), "w") as f:
            json.dump(self.meta, f, indent=2, default=str)

    def finish(self, status, summary):
        self.meta.update(status=status, finished_utc=_dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
        self.save_meta()
        row = dict(run_id=self.id, status=status, **summary)
        idx = os.path.join(self.out_root, "index.csv")
        df = pd.DataFrame([row])
        if os.path.exists(idx):   # rewrite so that columns stay aligned when new fields appear
            df = pd.concat([pd.read_csv(idx), df], ignore_index=True)
        df.to_csv(idx, index=False)
