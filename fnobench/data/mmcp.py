"""Mechanical MNIST Crack Path (Mohammadzadeh & Lejeune, 2021), 64x64 version, OpenBU https://hdl.handle.net/2144/42757.

Phase-field brittle fracture (FEniCS) on the unit square, initial crack (notch) of length 0.25 on the left edge.
Input: material field derived from the rigidity ratio (`mat<i>.txt`); target: final binary damage (`dmg<i>.txt`).
The four archives are downloaded once into <work_dir>/mmcp (kept), checked against their size and sha256, and the
140,000 text files are parsed once into <work_dir>/mmcp/mmcp_64.npz. The dataset's own train/test split is used.

The exit point does not exist here: no crack reaches the boundary (only the notch touches the left edge). The
decision is the crack path position (PathDecision on rows 25, 35, 45), and the notch, identical in every sample,
is excluded from Dice and chamfer. Decisions frozen before any training: see DECISIONS (also in meta.json)."""
import hashlib
import os

import numpy as np
import torch

from . import Dataset
from ..metrics import PathDecision

HANDLE = "https://hdl.handle.net/2144/42757"
CONTENT_URL = "https://open.bu.edu/server/api/core/bitstreams/{}/content"
# name: (bitstream id, size in bytes from the OpenBU API listing, sha256 measured on 2026-10-31)
FILES = {
    "mat-dist-train.7z": ("3290cb15-bbb6-4128-a361-c238a4eb3493", 373_608_067,
                          "761e55f8642d55c0afb163e0de5b1996beeaf2f546684c59b4cb0581338dbee6"),
    "mat-dist-test.7z": ("8680e2c8-d3db-49ff-bfd5-6f859dc8c26f", 62_441_426,
                         "e0363d7d91e4f0f54b1a14f84c5698900225f0c3e9e1cc2faf2d6f9edf21534a"),
    "dmg-train-64x64.7z": ("c13df1f7-ab18-4eca-8d35-ee290d02c316", 3_817_372,
                           "7d46918384df05566fae754e7049d8d59ca78db8120743a5416eddb453846a22"),
    "dmg-test-64x64.7z": ("6d4c3823-6fe9-426e-adb2-953b3091f1a8", 639_023,
                          "41b0cd9fefd15e00ea0466a68c8b6031b7ab3eabb2519064f90da256d1bbcdb0"),
}
N = {"train": 60_000, "test": 10_000}
RES = 64
CACHE = "mmcp_64.npz"
NOTCH_ROW, NOTCH_COLS = 19, range(0, 16)       # file orientation; identical in all 70,000 damage maps
PATH_ROWS = (25, 35, 45)

DECISIONS_1 = """\
1. Decision metric. The exit point does not exist in this data, so for mmcp:
   - PRIMARY "useful": tolerant Dice (r = 2 px) > 0.7, computed EXCLUDING the notch pixels
     (row 19, columns 0–15 in file orientation). The notch is identical in all 70,000 samples; keeping it
     inflates Dice (your mean-field baseline gets 0.578 almost from the notch alone).
   - DECISION "path_ok": crack path position. For rows 25, 35 and 45, take the crack centre column
     (mean column of pixels > 0.5 in that row) in prediction and truth; path_err = max over the 3 rows of
     |col_pred − col_true| (px); path_ok if path_err ≤ 2.5 px (same 3.9 % of the domain width as 5 px at 128²
     for pfm1). A row with no predicted crack pixel counts as path_err = 64 (cap), i.e. not ok.
   - Implementation: let a Dataset provide an optional `decision_fn(pred, true) -> (err_px, ok, label)`
     and `metric_mask` (pixels excluded from Dice/chamfer). `crack_scores` uses them when present and keeps
     the exit point otherwise. pfm1 and darcy must give bit-identical results to before (check with --quick).
     In the output columns, keep the existing names for pfm1; for mmcp the decision columns are named
     `path_err_px`, `path_ok_pct`, `path_flip_vs_fp32_pct`.
   - The policy for mmcp uses path_ok exactly as pfm1 uses exit_ok (keep FP32's path decisions within 1 point).

2. Input field. Read the simulation code (github.com/saeedmhz/phase-field) to establish what `mat<i>.txt`
   contains (normalized rigidity, inverse, or another field) and which file row is the physical top.
   Report the exact lines of code. Until then, name the input "material field derived from the rigidity ratio"
   in `info`. Normalize with training statistics only, whatever it is.

3. Baselines (store both in meta.json, Dice computed with the notch excluded):
   (a) mean training damage field thresholded so that its damaged area equals the training-median
       damaged area (≈ 117 px; compute the exact value from the training set);
   (b) all-zero prediction.
   The FP32 model must clearly beat (a); print a WARNING otherwise, as for pfm1.

4. Size and cost. Use the full official split (60,000 train / 10,000 test). Train 50 epochs (≈ 3 M sample
   updates; 200 epochs would cost ~4× more GPU time for an inference study), bs 32, lr 1e-3, loss mse_dice,
   modes 16, width 32, cin 1, residual_last False. Parse the 140,000 text files once and cache them as
   `work/mmcp/mmcp_64.npz` (float32 input, uint8 target), with the sha256 of the cache in `info`.
   Sensitivity stage: rank layers on the last 1,000 training samples (not 80), evaluate on test.

5. Downloads: all four archives via /server/api/core/bitstreams/<id>/content with the exact-size check AND
   the four sha256 values you measured today as constants in the loader. Refuse a file whose hash differs.
"""

DECISIONS_2 = """\
1. "Useful" for mmcp, per sample = tolerant Dice > 0.7 (notch excluded) AND path_ok (path_err ≤ 2.5 px).
   Reason to record: "Decided after computing baselines, before any model training: Dice alone is met by a
   constant mean field on 86.5 % of test samples, so it does not identify useful predictions."
   - E_u for mmcp uses this joint per-sample fraction as denominator.
   - The policy gate stays as it is (keep FP32's path decisions within 1 point).
   - The WARNING compares FP32 with the baselines on the JOINT useful fraction (margin 0.02), not on Dice.
   - pfm1 and darcy stay exactly as they are (their definitions were frozen before their results);
     the paper will state the difference explicitly. Keep them bit-identical.

2. Add a third baseline (c) "median training path": for each row from 19 to the median last crack row,
   the median of the training crack-centre columns; rasterize it 1 px wide, plus the notch.
   Report Dice, path_err, path_ok and the joint useful fraction for (a), (b), (c). Keep (a) as built
   (deterministic tie-break is fine; write the tie rule in info).

3. Input naming in info: "normalized rigidity val ∈ (0, 1]; rigidity ratio r = 1 + 3·val ∈ [1, 4]
   (phase_field_scc.py:156–160, fm = 4); E, G_f, f_t scale with r." Orientation: "file row 0 = physical
   bottom (y increases with row); notch at y = 0.3 (row 19); cracks grow upward toward the loaded top edge;
   path rows 25/35/45 ≈ y = 0.40/0.55/0.71." Also record the two discrepancies you found (d_min in generator vs
   simulation; 64×64 mat grid and 256→64 damage downsampling not produced by code in the repo), with the commit
   bb809e9 you read.

4. Fix quick-run weights for every dataset: when --quick, weights are named `<name>_quick.pt` (and
   `<name>_quick_s<seed>.pt`), so a quick run can never leave weights a full run would load. Add a CPU test.

5. Cache hashing: write a sidecar `mmcp_64.npz.sha256` with size and mtime; recompute the hash only if they
   change. Keep the archive size+sha256 checks as they are.
"""

# All decisions, frozen before any model training, in the order they were taken.
DECISIONS = [
    dict(date="2026-10-31", when="after inspecting the data, before writing the loader", text=DECISIONS_1),
    dict(date="2026-10-31", when="after computing baselines (a) and (b), before any model training",
         reason="Decided after computing baselines, before any model training: Dice alone is met by a constant mean "
                "field on 86.5 % of test samples, so it does not identify useful predictions.",
         text=DECISIONS_2),
]


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cached_sha256(path):
    """sha256 of a large file, recomputed only when its size or mtime differ from the sidecar <path>.sha256."""
    import json
    side = path + ".sha256"
    st = os.stat(path)
    try:
        s = json.load(open(side))
        if s["bytes"] == st.st_size and s["mtime_ns"] == st.st_mtime_ns:
            return s["sha256"]
    except (OSError, ValueError, KeyError):
        pass
    h = _sha256(path)
    with open(side, "w") as f:
        json.dump(dict(sha256=h, bytes=st.st_size, mtime_ns=st.st_mtime_ns), f)
    return h


def _check(path, size, sha):
    """None if the file has the expected size and sha256, otherwise the reason."""
    got = os.path.getsize(path)
    if got != size:
        return f"size {got} B, expected {size} B"
    h = _sha256(path)
    return None if h == sha else f"sha256 {h}, expected {sha}"


DOWNLOAD_URL = "https://open.bu.edu/bitstreams/{}/download"
# OpenBU answered 403 to a Colab (Google Cloud) machine on 2026-10-31 while the same URLs worked from a laptop.
_HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
                          "Chrome/120.0.0.0 Safari/537.36", "Accept": "application/octet-stream,*/*"}


def _fetch(uid, dest):
    """Try the DSpace content endpoint, then the public download URL. Returns None or the reason of failure.
    A response that is HTML (login page) is a failure, whatever its status."""
    import requests
    reasons = []
    for tmpl in (CONTENT_URL, DOWNLOAD_URL):
        url = tmpl.format(uid)
        try:
            with requests.get(url, stream=True, timeout=300, headers=_HEADERS) as r:
                ctype = r.headers.get("content-type", "")
                if r.status_code != 200 or "html" in ctype:
                    reasons.append(f"{url}: HTTP {r.status_code}, {ctype or 'no content-type'}")
                    continue
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                return None
        except Exception as e:
            reasons.append(f"{url}: {str(e).splitlines()[0][:150]}")
    return "; ".join(reasons)


def _download(data_dir, log):
    missing = []
    for name, (uid, size, sha) in FILES.items():
        path = os.path.join(data_dir, name)
        if os.path.exists(path):
            bad = _check(path, size, sha)
            if bad is None:
                continue
            raise RuntimeError(f"{path} is present but wrong ({bad}); remove it to download it again")
        log(f"downloading {name} ({size / 1e6:.1f} MB)")
        why = _fetch(uid, path + ".part")
        if why is not None:
            missing.append(f"{name}: {why}")
            continue
        bad = _check(path + ".part", size, sha)
        if bad is not None:
            raise RuntimeError(f"{name} refused: {bad} (left as {path}.part)")
        os.replace(path + ".part", path)
    if missing:
        raise RuntimeError(
            "OpenBU refused the download from this machine. Copy the four archives (from a machine where the "
            f"download works, e.g. your laptop's work/mmcp/) into {data_dir} and run again; their size and "
            "sha256 are checked.\n  " + "\n  ".join(missing))


def _parse_archive(path, prefix, n, dtype):
    """Parse the n text grids `<prefix><i>.txt` of a 7z archive into an (n, 64, 64) array, in memory
    (no extraction to disk: 140,000 small files would be very slow on Drive)."""
    import py7zr
    from py7zr.io import Py7zBytesIO, WriterFactory

    out = np.empty((n, RES, RES), dtype=dtype)
    seen = np.zeros(n, dtype=bool)

    def parse(fname, buf):
        base = os.path.basename(fname)
        if not (base.startswith(prefix) and base.endswith(".txt")):
            return
        i = int(base[len(prefix):-4])
        buf.seek(0)
        v = np.fromstring(buf.read().decode(), dtype=np.float32, sep=" ")
        if v.size != RES * RES:
            raise ValueError(f"{fname}: {v.size} values, expected {RES * RES}")
        out[i] = v.reshape(RES, RES)
        seen[i] = True

    class Parsing(WriterFactory):     # parse each file as soon as the next one starts: bounded memory
        def __init__(self):
            self.pending = None

        def create(self, filename):
            self.done()
            self.pending = (filename, Py7zBytesIO(filename, 1 << 24))
            return self.pending[1]

        def done(self):
            if self.pending is not None:
                parse(*self.pending)
                self.pending = None

    fac = Parsing()
    with py7zr.SevenZipFile(path) as z:
        z.extractall(factory=fac)
    fac.done()
    if not seen.all():
        raise ValueError(f"{path}: {int((~seen).sum())} of {n} samples missing")
    return out


def _cache(data_dir, log):
    cpath = os.path.join(data_dir, CACHE)
    if not os.path.exists(cpath):
        log("parsing the 140,000 text files once (a few minutes) ...")
        arr = {}
        for split in ["train", "test"]:
            arr[f"X_{split}"] = _parse_archive(os.path.join(data_dir, f"mat-dist-{split}.7z"), "mat", N[split], np.float32)
            d = _parse_archive(os.path.join(data_dir, f"dmg-{split}-64x64.7z"), "dmg", N[split], np.float32)
            if not np.isin(d, (0.0, 1.0)).all():
                raise ValueError(f"dmg-{split}: values other than 0 and 1")
            arr[f"Y_{split}"] = d.astype(np.uint8)
        np.savez(cpath + ".part.npz", **arr)
        os.replace(cpath + ".part.npz", cpath)
        log(f"cache written: {cpath} ({os.path.getsize(cpath) / 1e9:.2f} GB)")
    with np.load(cpath) as z:
        arr = {k: z[k] for k in z.files}
    return arr, cpath


def notch_mask():
    m = torch.zeros(RES, RES, dtype=torch.bool)
    m[NOTCH_ROW, list(NOTCH_COLS)] = True
    return m


def median_path(Y):
    """Baseline (c): rows NOTCH_ROW..median last crack row; in each, the median over training samples of the crack
    centre column (samples without crack pixel in that row ignored), rounded half up; consecutive rows joined by
    a horizontal run on the upper row (1 px wide, 8-connected); plus the notch. Returns (field, last_row)."""
    b = Y.astype(bool)
    last = int(np.floor(np.median([np.where(y.any(1))[0].max() for y in b]) + 0.5))
    n = b.sum(2)
    centre = np.where(n > 0, (b * np.arange(RES)).sum(2) / np.maximum(n, 1), np.nan)
    rows = list(range(NOTCH_ROW, last + 1))
    cols = [int(np.floor(np.nanmedian(centre[:, r]) + 0.5)) for r in rows]
    f = np.zeros((RES, RES), dtype=np.float32)
    f[NOTCH_ROW, list(NOTCH_COLS)] = 1.0
    for i, (r, c) in enumerate(zip(rows, cols)):
        f[r, c] = 1.0
        if i + 1 < len(cols) and abs(cols[i + 1] - c) > 1:
            step = 1 if cols[i + 1] > c else -1
            f[r, c:cols[i + 1]:step] = 1.0
    return f, last


def load(work_dir, quick=False, data_seed=0, log=print):
    data_dir = os.path.join(work_dir, "mmcp")
    os.makedirs(data_dir, exist_ok=True)
    if os.path.exists(os.path.join(data_dir, CACHE)):
        log(f"mmcp: using the existing cache {CACHE} (archives not needed)")
    else:
        _download(data_dir, log)
    arr, cpath = _cache(data_dir, log)
    csha = _cached_sha256(cpath)
    n_tr, n_te = (512, 128) if quick else (N["train"], N["test"])   # official split; quick: first samples of each
    Xtr, Xte = arr["X_train"][:n_tr], arr["X_test"][:n_te]
    Ytr, Yte = arr["Y_train"][:n_tr], arr["Y_test"][:n_te]
    notch_share = float(Ytr[:, NOTCH_ROW, list(NOTCH_COLS)].all(1).mean())
    if notch_share < 1.0:
        raise ValueError(f"notch (row {NOTCH_ROW}, cols 0-15) damaged in only {100 * notch_share:.2f} % of training maps")
    mu, sd = float(Xtr.mean(dtype=np.float64)), float(Xtr.std(dtype=np.float64))     # training statistics only
    to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).unsqueeze(1)
    X_train, X_test = (to_t(Xtr) - mu) / sd, (to_t(Xte) - mu) / sd
    Y_train, Y_test = to_t(Ytr).clamp(0, 1), to_t(Yte).clamp(0, 1)

    # baseline (a): mean training damage, keeping its k highest pixels, k = training-median damaged area
    areas = Ytr.reshape(len(Ytr), -1).sum(1)
    median_area = float(np.median(areas))
    k = int(round(median_area))
    mean_field = Ytr.mean(0, dtype=np.float64)
    top = np.argsort(-mean_field.ravel(), kind="stable")[:k]
    base_a = np.zeros(RES * RES, dtype=np.float32)
    base_a[top] = 1.0
    base_c, last_row = median_path(Ytr)
    baselines = {"mean_train_area_matched": torch.from_numpy(base_a.reshape(1, 1, RES, RES)),
                 "all_zero": torch.zeros(1, 1, RES, RES),
                 "median_train_path": torch.from_numpy(base_c.reshape(1, 1, RES, RES))}
    log(f"mmcp: train {n_tr} / test {n_te} (official split) | input mean {mu:.4f} sd {sd:.4f} (train) | "
        f"median damaged area {median_area:g} px | notch present in 100 % of training maps")

    files = {n: dict(bitstream=u, url=CONTENT_URL.format(u), bytes=s, sha256=h) for n, (u, s, h) in FILES.items()}
    return Dataset(
        name="mmcp", task="crack", weights_name="fno_mmcp",
        X_train=X_train, Y_train=Y_train, X_test=X_test, Y_test=Y_test,
        model_kwargs=dict(cin=1, cout=1, modes=8 if quick else 16, width=16 if quick else 32, residual_last=False),
        train_kwargs=dict(epochs=3 if quick else 50, lr=1e-3, bs=32, loss="mse_dice"),
        resolution=RES, tolerances=dict(dice_tol=0.7, path_px=2.5),
        decision_fn=PathDecision(PATH_ROWS, tol_px=2.5), metric_mask=notch_mask(), baselines=baselines,
        sensitivity_select=min(1000, n_tr), useful_needs_decision=True,
        info=dict(
            source="Mechanical MNIST Crack Path, Mohammadzadeh & Lejeune (2021), OpenBU", handle=HANDLE,
            licence="CC BY-SA 4.0 (Fashion-MNIST bitmaps: MIT, Zalando)", files=files,
            cache=dict(path=cpath, sha256=csha, bytes=os.path.getsize(cpath)),
            n_train=n_tr, n_test=n_te, split="official OpenBU train/test split, samples in file-index order",
            input="mat<i>.txt: normalized rigidity val ∈ (0, 1]; rigidity ratio r = 1 + 3·val ∈ [1, 4] "
                  "(phase_field_scc.py:156–160, fm = 4); E, G_f, f_t scale with r. 64x64, normalized with training "
                  f"mean {mu:.6g} and sd {sd:.6g}",
            target="final damage (dmg<i>.txt, binary), 64x64, clamped to [0, 1]",
            orientation="file row 0 = physical bottom (y increases with row); notch at y = 0.3 (row 19); cracks grow "
                        "upward toward the loaded top edge; path rows 25/35/45 ≈ y = 0.40/0.55/0.71. All arrays and "
                        "metrics use file orientation.",
            simulation_code=dict(
                repo="https://github.com/saeedmhz/phase-field", commit="bb809e97847f8ea4f6047e2bffc04530849c77e3",
                evidence=["code/matdist_generator.py:37 returns val = 1 if d < d_min else d_min/(beta*d_min + (1-beta)*d)",
                          "code/phase_field_scc.py:123 fm = 4; :156 rigidity ratio (val*(fm - 1) + 1); :158-160 G_f, "
                          "f_t, E scaled by (val*(fm - 1) + 1)",
                          "code/matdist_generator.py:23-25 and phase_field_scc.py:48-50: y increases with the row index",
                          "code/phase_field_scc.py:192 notch at y = -0.2 (domain [-0.5, 0.5]), x <= -0.25"],
                discrepancies=["d_min differs: generator (0.25/28)**2 (matdist_generator.py:29) vs simulation "
                               "(eta*0.3/28)**2 = (0.21/28)**2 (phase_field_scc.py:141)",
                               "the 64x64 mat grid and the 256->64 damage downsampling are not produced by code in "
                               "the repository (the generator writes res = 1024; the simulation writes 256x256)"]),
            notch=dict(row=NOTCH_ROW, cols=[NOTCH_COLS.start, NOTCH_COLS.stop - 1],
                       excluded_from=["dice_tol", "dice_strict", "chamfer"]),
            path_rows=list(PATH_ROWS),
            useful="per sample: tolerant Dice (r = 2 px, notch excluded) > 0.7 AND path_err <= 2.5 px; "
                   "E_u uses this joint fraction (differs from pfm1, where useful = tolerant Dice only)",
            tolerance_justification="dice_tol 0.7 as pfm1; path 2.5 px at 64^2 is the same share of the domain width "
                                    "(3.9 %) as 5 px at 128^2 for pfm1",
            baseline_a=dict(median_damaged_area_px=median_area, k_pixels=k,
                            rule="k highest pixels of the mean training damage field; ties broken by numpy "
                                 "argsort(-mean, kind='stable'), i.e. lowest flat index (row-major) first"),
            baseline_c=dict(last_row=last_row,
                            rule="rows 19..median last crack row (median rounded half up); per row, median over "
                                 "training samples of the crack-centre column (rows without crack ignored), rounded "
                                 "half up; consecutive rows joined by a horizontal run on the upper row (1 px wide, "
                                 "8-connected); plus the notch"),
            decisions=DECISIONS),
    )
