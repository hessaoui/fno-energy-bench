"""CPU tests of the mmcp decision metrics: notch exclusion from Dice, and the crack-path error."""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fnobench import tasks as T                              # noqa: E402
from fnobench.data import Dataset                            # noqa: E402
from fnobench.data.mmcp import PATH_ROWS, notch_mask         # noqa: E402
from fnobench.metrics import PathDecision                    # noqa: E402


def crack(cols_by_row, notch=True):
    """(1, 1, 64, 64) binary field: the notch (row 19, cols 0-15) plus one pixel per row at the given column."""
    f = torch.zeros(1, 1, 64, 64)
    if notch:
        f[0, 0, 19, :16] = 1
    for r, c in cols_by_row.items():
        f[0, 0, r, c] = 1
    return f


def diagonal(shift=0):
    return {r: min(63, 20 + r + shift) for r in range(20, 53)}


def ds_for(Y, masked):
    return Dataset(name="t", task="crack", weights_name="t", X_train=Y, Y_train=Y, X_test=Y, Y_test=Y,
                   model_kwargs={}, train_kwargs={}, resolution=64, tolerances=dict(dice_tol=0.7, path_px=2.5),
                   decision_fn=PathDecision(PATH_ROWS, tol_px=2.5), metric_mask=notch_mask() if masked else None)


def test_notch_is_excluded_from_dice():
    true = crack(diagonal())
    notch_only = crack({})                       # predicts the notch and nothing else
    with_notch = T.crack_scores(ds_for(true, masked=False), notch_only)[0]["dice_tol2px"]
    without = T.crack_scores(ds_for(true, masked=True), notch_only)[0]["dice_tol2px"]
    assert with_notch > 0.3                      # the notch alone earns Dice when it is counted
    assert without < 1e-3                        # and nothing once it is excluded
    perfect = T.crack_scores(ds_for(true, masked=True), true.clone())[0]["dice_tol2px"]
    assert abs(perfect - 1.0) < 1e-6


def test_path_error_and_cap():
    dec = PathDecision(PATH_ROWS, tol_px=2.5)
    true = torch.cat([crack(diagonal())] * 3)
    pred = torch.cat([crack(diagonal(2)),        # 2 px off on every row: ok
                      crack(diagonal(3)),        # 3 px off: not ok
                      crack({r: c for r, c in diagonal().items() if r != 35})])   # no pixel on row 35: capped
    err, ok, name = dec(pred, true)
    assert name == "path"
    assert torch.allclose(err, torch.tensor([2.0, 3.0, 64.0]))
    assert ok.tolist() == [True, False, False]


def test_pfm1_default_keeps_exit_columns():
    Y = crack(diagonal())
    ds = Dataset(name="t", task="crack", weights_name="t", X_train=Y, Y_train=Y, X_test=Y, Y_test=Y,
                 model_kwargs={}, train_kwargs={}, resolution=64, tolerances=dict(dice_tol=0.7, exit_px=5.0))
    out = T.crack_scores(ds, Y.clone())[0]
    assert list(out) == ["dice_tol2px", "dice_strict", "rel_l2", "chamfer_px", "exit_err_px", "useful_pct",
                         "exit_ok_pct", "useful_flip_vs_fp32_pct", "exit_flip_vs_fp32_pct", "side_flip_vs_fp32_pct",
                         "pixel_flip_vs_fp32_pct"]


def test_useful_is_joint_when_required():
    true = torch.cat([crack(diagonal())] * 2)
    pred = torch.cat([crack(diagonal(1)), crack(diagonal(3))])    # both close in Dice; the second fails the path
    ds = ds_for(true, masked=True)
    alone = T.crack_scores(ds, pred)[1]["useful"].tolist()
    ds.useful_needs_decision = True
    joint = T.crack_scores(ds, pred)[1]["useful"].tolist()
    assert alone == [True, True] and joint == [True, False]


def test_median_path_baseline():
    from fnobench.data.mmcp import median_path
    Y = torch.cat([crack(diagonal()), crack(diagonal()), crack(diagonal(2))])[:, 0].numpy()
    f, last = median_path(Y)
    assert last == 52
    assert f[19, :16].all()                                     # notch
    assert all(f[r].sum() >= 1 for r in range(19, 53)) and f[53:].sum() == 0
    assert f[30, 50] == 1                                       # median of 50, 50, 52
    p = torch.from_numpy(f)[None, None]
    err, ok, _ = PathDecision(PATH_ROWS, tol_px=2.5)(p, crack(diagonal()))
    assert err.item() == 0.0 and ok.item()


def test_cache_hash_sidecar(tmp_path):
    from fnobench.data import mmcp
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    h = mmcp._cached_sha256(str(f))
    assert h == mmcp._sha256(str(f)) and (tmp_path / "x.bin.sha256").exists()
    calls = []
    orig = mmcp._sha256
    mmcp._sha256 = lambda p: calls.append(p) or orig(p)
    try:
        assert mmcp._cached_sha256(str(f)) == h and calls == []        # unchanged: no rehash
        f.write_bytes(b"abcd")
        assert mmcp._cached_sha256(str(f)) != h and len(calls) == 1    # size changed: rehash
    finally:
        mmcp._sha256 = orig
