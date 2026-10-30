"""Task-specific accuracy, 'useful prediction' definition, layer sensitivity and inference policy."""
import numpy as np
import pandas as pd
import torch

from .env import DEV
from .metrics import chamfer, dice, dice_tol, exit_metrics, rel_l2
from .precision import make_emulated, quant_layers


@torch.no_grad()
def predict(fn, X, bs=32):
    return torch.cat([fn(X[i:i + bs].to(DEV)).float().cpu().clone() for i in range(0, len(X), bs)])


# ---------- field task (e.g. Darcy): useful if relative L2 on the physical field < tolerance ----------
def field_accuracy(ds, variants, X=None, Y_phys=None):
    X = ds.X_test if X is None else X
    Y_phys = ds.to_physical(ds.Y_test) if Y_phys is None else Y_phys
    tol = ds.tolerances["rel_l2"]
    acc, ref = {}, None
    for name in ["fp32"] + [n for n in variants if n != "fp32"]:
        u = ds.to_physical(predict(variants[name][0], X, ds.predict_bs))
        if name == "fp32":
            ref = u
        e = rel_l2(u, Y_phys)
        acc[name] = dict(rel_l2_mean=float(e.mean()), rel_l2_p95=float(e.quantile(0.95)),
                         frac_useful=float((e < tol).float().mean()), drift_vs_fp32=float(rel_l2(u, ref).mean()))
    return acc


# ---------- crack task (e.g. fracture): decision metrics ----------
def crack_scores(ds, pr, ref=None, Y=None):
    Y = ds.Y_test if Y is None else Y
    dt_ = dice_tol(pr, Y)
    useful = dt_ > ds.tolerances["dice_tol"]
    ex, sides = exit_metrics(pr, Y)
    exit_ok = ex <= ds.tolerances["exit_px"]
    r_ = dict(pr=pr, useful=useful, exit_ok=exit_ok, sides=sides)
    ref = ref or r_
    out = dict(dice_tol2px=float(dt_.mean()), dice_strict=float(dice(pr, Y).mean()),
               rel_l2=float(rel_l2(pr, Y).mean()), chamfer_px=float(chamfer(pr, Y).mean()),
               exit_err_px=float(ex.mean()), useful_pct=float(100 * useful.float().mean()),
               exit_ok_pct=float(100 * exit_ok.float().mean()),
               useful_flip_vs_fp32_pct=float(100 * (useful != ref["useful"]).float().mean()),
               exit_flip_vs_fp32_pct=float(100 * (exit_ok != ref["exit_ok"]).float().mean()),
               side_flip_vs_fp32_pct=float(100 * np.mean([a != b for a, b in zip(sides, ref["sides"])])),
               pixel_flip_vs_fp32_pct=float(100 * ((pr > 0.5) != (ref["pr"] > 0.5)).float().mean()))
    return out, r_


def crack_accuracy(ds, variants):
    acc, ref = {}, None
    for name in ["fp32"] + [n for n in variants if n != "fp32"]:
        pr = predict(variants[name][0], ds.X_test, ds.predict_bs).clamp(0, 1)
        if name == "fp32":
            _, ref = crack_scores(ds, pr)
        acc[name], _ = crack_scores(ds, pr, ref)
    return acc, ref


def persistence_baseline(ds):
    """Tolerant Dice of 'final damage = last input step'. The model must beat it for results to mean anything."""
    return float(dice_tol(ds.X_test[:, -1:], ds.Y_test).mean())


def layer_sensitivity(ds, model, acc, ref, formats=("fp8_e5m2", "fp4"), n_select=80):
    """Which layers change decisions in low precision, and how many must stay FP32.

    To avoid selecting on the test set, layers are RANKED on a selection set taken from the end of the training
    set (the model has seen it, but no test case is used for any choice); the resulting mixed-precision models
    are then EVALUATED on the test set. One layer at a time in low precision (emulated), the rest FP32; then the
    k most sensitive layers are kept in FP32 and all others are quantized."""
    Xs, Ys = ds.X_train[-n_select:], ds.Y_train[-n_select:]
    pred_s = lambda f: predict(f, Xs, ds.predict_bs).clamp(0, 1)
    acc_s, ref_s = crack_scores(ds, pred_s(lambda x: model(x)), Y=Ys)
    _, ref_s = crack_scores(ds, ref_s["pr"], Y=Ys)
    layers = quant_layers(model)
    nparams = {n: sum(p.numel() for p in m.parameters(recurse=False)) for n, m in model.named_modules() if n in layers}
    total = sum(nparams.values())
    rows = []
    for fmt in formats:
        for lay in layers:
            me = make_emulated(model, fmt, only={lay})
            sc, _ = crack_scores(ds, pred_s(lambda x: me(x)), ref_s, Y=Ys)
            rows.append(dict(format=fmt, layer=lay, ranked_on=f"train[-{n_select}:]",
                             weight_share_pct=100 * nparams[lay] / total,
                             d_chamfer_px=sc["chamfer_px"] - acc_s["chamfer_px"],
                             d_exit_px=sc["exit_err_px"] - acc_s["exit_err_px"],
                             useful_flip_pct=sc["useful_flip_vs_fp32_pct"], exit_flip_pct=sc["exit_flip_vs_fp32_pct"]))
            del me
    sens = pd.DataFrame(rows)
    sens["score"] = sens.useful_flip_pct + sens.exit_flip_pct + sens.d_chamfer_px.clip(lower=0) * 10
    mixed = []
    for fmt in formats:
        order = sens[sens.format == fmt].sort_values("score", ascending=False).layer.tolist()
        for k in [0, 1, 2, 3]:
            keep = set(order[:k])
            me = make_emulated(model, fmt, only=set(layers) - keep)
            sc, _ = crack_scores(ds, predict(lambda x: me(x), ds.X_test, ds.predict_bs).clamp(0, 1), ref)
            mixed.append(dict(format=fmt, evaluated_on="test", layers_kept_fp32=", ".join(order[:k]) or "none",
                              low_precision_weight_pct=100 * (1 - sum(nparams[c] for c in keep) / total),
                              **{c: sc[c] for c in ["dice_tol2px", "chamfer_px", "exit_err_px",
                                                    "useful_flip_vs_fp32_pct", "exit_flip_vs_fp32_pct"]}))
            del me
    return sens, pd.DataFrame(mixed)


# ---------- energy per useful prediction and policy ----------
def add_useful(table, frac_useful):
    """frac_useful: {variant: fraction in [0, 1]}. E_u = raw energy per prediction / fraction useful."""
    t = pd.DataFrame(table)
    t["frac_useful"] = t["variant"].map(frac_useful)
    t["E_u_mJ"] = t["mJ_raw_per_sample"] / t["frac_useful"].replace(0, np.nan)
    ref = t[t.variant == "fp32"].set_index("batch")
    t["speedup_vs_fp32"] = t.apply(lambda r: ref.loc[r.batch, "p50_ms"] / r.p50_ms, axis=1)
    t["energy_vs_fp32_pct"] = t.apply(lambda r: 100 * (r.mJ_raw_per_sample / ref.loc[r.batch, "mJ_raw_per_sample"] - 1), axis=1)
    return t.sort_values(["batch", "variant"]).reset_index(drop=True)


def policy_table(table, gpu_tag, min_useful=0.99, log=print):
    """Per batch size: the lowest-energy configuration among those meeting the declared tolerance."""
    rows = []
    for bs, g in table.groupby("batch"):
        ok = g[g["frac_useful"] >= min_useful]
        within = not ok.empty
        if not within:
            log(f"batch {bs}: no configuration meets the declared tolerance")
            ok = g
        base = g[g.variant == "fp32"].iloc[0]
        key = "mJ_raw_per_sample" if ok.mJ_raw_per_sample.notna().any() else "p50_ms"
        e = ok.loc[ok[key].idxmin()]
        l = ok.loc[ok.p50_ms.idxmin()]
        rows.append(dict(gpu=gpu_tag, batch=bs, within_tolerance=within, lowest_energy=e.variant,
                         mJ=e.mJ_raw_per_sample, ms=e.p50_ms,
                         energy_gain_vs_fp32_pct=100 * (1 - e.mJ_raw_per_sample / base.mJ_raw_per_sample),
                         speedup_vs_fp32=base.p50_ms / e.p50_ms, fastest=l.variant, ms_fastest=l.p50_ms))
    return pd.DataFrame(rows)
