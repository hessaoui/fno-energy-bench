#!/usr/bin/env python
"""Energy per useful prediction: one protocol, any dataset, model, GPU and seed.

Examples
  python run.py --data darcy --model fno --seed 0
  python run.py --data pfm1 --seeds 0 1 2 --stages accuracy batch sensitivity
  python run.py --data darcy --quick            # 2-minute smoke test (also works on CPU)

Stages: accuracy, batch, resolution (datasets that support it), profile, sensitivity (crack task).
Each run writes <out>/runs/<run_id>/ (meta.json, log.txt, *.csv) and appends one line to <out>/index.csv.
"""
import argparse
import os
import sys
import traceback

STAGES = ["accuracy", "batch", "resolution", "profile", "sensitivity"]

# Reference weights used for every v3/v4 result in the paper (identical on T4, L4, A100, RTX PRO 6000).
REFERENCE_WEIGHTS = {
    "fno_darcy.pt": "f6abe0554c58e8bc0224218970fd8d32d63dbcbb691c3ebc8aaec771a8bb4a92",
    "fno_rupture.pt": "43b400c79cd3875e9c5ecfd7e3fcde7e3e0fb39639b7db1444b0e7df93547005",
}


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="dataset name (see fnobench/data/__init__.py)")
    p.add_argument("--model", default="fno")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--seed", type=int, default=None, help="training seed (0 = the weights of notebooks v3-v4)")
    g.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--data-seed", type=int, default=0, help="seed of the data split / generation (keep fixed)")
    p.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
    p.add_argument("--quick", action="store_true", help="reduced sizes: smoke test only, never for the paper")
    p.add_argument("--work", default=None, help="folder with weights and downloaded data (default: Drive in Colab)")
    p.add_argument("--out", default=None, help="results folder (default: <work>/results)")
    p.add_argument("--no-train", action="store_true", help="fail instead of training if the weights are missing")
    p.add_argument("--retrain-reference", action="store_true",
                   help="allow training seed-0 weights when the reference file is missing (results not comparable)")
    p.add_argument("--idle-w", type=float, default=None, help=argparse.SUPPRESS)       # set by the parent process
    p.add_argument("--idle-pstate", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--hf-repo", default=None, help="Hugging Face repo to fetch missing weights from, e.g. user/fno-energy-bench")
    return p.parse_args()


def weights_path(work, ds, model, seed, quick=False):
    """<base>.pt / <base>_s<seed>.pt; with --quick, <base>_quick.pt / <base>_quick_s<seed>.pt, so that a smoke
    test can never leave weights that a full run would load."""
    base = ds.weights_name if model == "fno" else f"{model}_{ds.name}"
    base += "_quick" if quick else ""
    return os.path.join(work, f"{base}.pt" if seed == 0 else f"{base}_s{seed}.pt")


def fetch_from_hf(repo, path, log):
    try:
        from huggingface_hub import hf_hub_download
        local = hf_hub_download(repo_id=repo, filename=f"weights/{os.path.basename(path)}",
                                local_dir=os.path.dirname(path) + "/_hf")
        os.replace(local, path)
        log(f"weights fetched from Hugging Face {repo}")
    except Exception as e:
        log(f"no weights on Hugging Face ({str(e).splitlines()[0][:120]})")


def runtime_idle(proto, quick):
    """True idle, measured once per machine boot and GPU, before any GPU work, then reused.

    A second `run.py` in the same Colab runtime (e.g. a queue `run.py A ; run.py B`) would otherwise measure
    'idle' right after minutes of GPU work and get a warm, inflated value. The first measurement of the boot is
    cached in /tmp (emptied when a Colab runtime is recreated) and reused, with its origin recorded."""
    import json
    import time
    from fnobench.energy import measure_true_idle, NV, pynvml
    try:
        boot = open("/proc/sys/kernel/random/boot_id").read().strip()
    except Exception:
        boot = "unknown-boot"
    try:
        uuid = pynvml.nvmlDeviceGetUUID(NV) if NV is not None else "cpu"
        uuid = uuid.decode() if isinstance(uuid, bytes) else uuid
    except Exception:
        uuid = "unknown-gpu"
    cache = os.path.join("/tmp", f"fnobench_idle_{uuid}.json")
    if not quick and os.path.exists(cache):
        try:
            c = json.load(open(cache))
            if c.get("boot") == boot:
                return c["idle_w"], c["pstate"], f"cached: first measurement of this boot ({c['when_utc']})"
        except Exception:
            pass
    idle_w, ps = measure_true_idle(proto["idle_settle_s"], proto["idle_measure_s"])
    if not quick:
        try:
            json.dump(dict(boot=boot, idle_w=idle_w, pstate=ps,
                           when_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), open(cache, "w"))
        except Exception:
            pass
    return idle_w, ps, "measured now (first run.py of this boot)"


def one_run(a, seed, idle_w, idle_pstate, gpu, tag):
    import numpy as np
    import pandas as pd
    import torch
    from fnobench import bench as B, tasks as T
    from fnobench.data import get_dataset
    from fnobench.energy import peaks
    from fnobench.env import DEV, free_gpu, seed_all
    from fnobench.models import build_model
    from fnobench.report import Run, sha256
    from fnobench.train import train_or_load
    from fnobench.variants import build_variants

    work = a.work
    run = Run(a.out, tag, a.data, a.model, seed, a.quick)
    log = run.log
    proto = B.PROTOCOL_QUICK if a.quick else B.PROTOCOL_FULL
    run.save_meta(gpu=gpu, idle_true_W=idle_w, idle_pstate=idle_pstate, protocol=proto, data=a.data, model=a.model,
                  seed=seed, data_seed=a.data_seed, quick=a.quick, stages=a.stages, torch=torch.__version__,
                  fresh_process=True, idle_source=os.environ.get("FNOBENCH_IDLE_SOURCE", "this process"))
    summary = dict(gpu=tag, data=a.data, model=a.model, seed=seed, quick=a.quick)
    try:
        ds = get_dataset(a.data, work_dir=work, quick=a.quick, data_seed=a.data_seed, log=log)
        seed_all(seed)
        model = build_model(a.model, **ds.model_kwargs)
        wpath = weights_path(work, ds, a.model, seed, a.quick)
        if not os.path.exists(wpath) and a.hf_repo:
            fetch_from_hf(a.hf_repo, wpath, log)
        ref_name = os.path.basename(wpath) in REFERENCE_WEIGHTS and not a.quick
        if not os.path.exists(wpath) and ref_name and not a.retrain_reference:
            raise FileNotFoundError(
                f"reference weights missing: {wpath}. Put the paper's {os.path.basename(wpath)} in this folder "
                f"(or pass --hf-repo). Seed 0 never retrains silently; use --retrain-reference only on purpose.")
        if not os.path.exists(wpath) and a.no_train:
            raise FileNotFoundError(f"weights missing: {wpath} (--no-train)")
        model, how = train_or_load(model, wpath, log=log, Xtr=ds.X_train, Ytr=ds.Y_train, **ds.train_kwargs)
        n_params = sum(p.numel() for p in model.parameters())
        wsha = sha256(wpath)
        expected = None if a.quick else REFERENCE_WEIGHTS.get(os.path.basename(wpath))
        matches = None if expected is None else (wsha == expected)
        if matches is False:
            log(f"WARNING: {os.path.basename(wpath)} differs from the reference weights of the paper "
                f"(sha256 {wsha[:12]}... vs {expected[:12]}...); results are NOT comparable with v3/v4")
        run.save_meta(dataset=ds.info, task=ds.task, resolution=ds.resolution, tolerances=ds.tolerances,
                      weights=dict(path=wpath, sha256=wsha, how=how, n_params=n_params, matches_reference=matches))
        summary.update(weights_match_reference=matches)
        log(f"model {a.model}: {n_params:,} parameters ({how})")
        bench = B.Bench(proto, idle_w, tag, log=log)

        # ---- accuracy for every precision ----
        variants = build_variants(model, probe=ds.X_test, log=log)
        log("variants: " + ", ".join(variants))
        if ds.task == "field":
            acc = T.field_accuracy(ds, variants)
            frac = {k: v["frac_useful"] for k, v in acc.items()}
            min_useful = 0.99
        else:
            acc, ref = T.crack_accuracy(ds, variants)
            if ds.baselines is None:
                base = T.persistence_baseline(ds)
                run.save_meta(persistence_dice_tol=base)
                if acc["fp32"]["dice_tol2px"] <= base + 0.02:
                    log("WARNING: the model does not beat persistence; differences between formats are not interpretable")
            else:
                bases = T.baseline_scores(ds)
                run.save_meta(baselines=bases)
                u32 = acc["fp32"]["useful_pct"] / 100
                log("baselines (useful fraction | tolerant Dice): "
                    + ", ".join(f"{k} {v['useful_pct'] / 100:.3f} | {v['dice_tol2px']:.3f}" for k, v in bases.items())
                    + f" || fp32 model {u32:.3f} | {acc['fp32']['dice_tol2px']:.3f}")
                for k, v in bases.items():   # compared on the fraction of useful predictions (margin 0.02)
                    if u32 <= v["useful_pct"] / 100 + 0.02:
                        log(f"WARNING: the model does not beat the baseline '{k}' on the useful fraction; "
                            "differences between formats are not interpretable")
            dn = T.decision_name(ds)
            ex32 = acc["fp32"][f"{dn}_ok_pct"]
            # a configuration counts as useful only if it keeps (within 1 point) the FP32 decisions
            # (exit point for pfm1, crack path for mmcp)
            frac = {k: (v["useful_pct"] / 100 if v[f"{dn}_ok_pct"] >= ex32 - 1 else 0.0) for k, v in acc.items()}
            min_useful = frac["fp32"] - 0.01
        run.save_table("accuracy", pd.DataFrame(acc).T.rename_axis("variant").reset_index())
        summary.update(fp32_useful=frac["fp32"])

        # ---- batch sweep ----
        if "batch" in a.stages:
            bss = proto["batch_sweep"] if ds.task == "field" else proto["crack_batches"]
            t = T.add_useful(bench.run(variants, ds.X_test, bss, case=f"{ds.name}{ds.resolution}"), frac)
            run.save_table("bench_batch", t)
            pol = T.policy_table(t, tag, min_useful=min_useful, log=log)
            run.save_table("policy", pol)
            summary.update(best_b1=pol[pol.batch == bss[0]].lowest_energy.iloc[0] if len(pol) else None)

        # ---- layer sensitivity and mixed precision (crack task) ----
        if "sensitivity" in a.stages and ds.task == "crack":
            sens, mixed = T.layer_sensitivity(ds, model, acc, ref)
            run.save_table("layer_sensitivity", sens)
            run.save_table("mixed_precision", mixed)

        variants = None
        free_gpu()

        # ---- resolution sweep and profile ----
        if ("resolution" in a.stages or "profile" in a.stages) and ds.at_resolution is not None:
            pk32, pkh = peaks(gpu)
            res_rows, prof_rows = [], []
            for s in (proto["res_sweep"] if "resolution" in a.stages else [ds.resolution]):
                if s == ds.resolution:
                    X_s, Y_s = ds.X_test, ds.to_physical(ds.Y_test)
                else:
                    X_s, Y_s = ds.at_resolution(s)
                # CUDA Graphs only up to 128x128: at 256x256 each graph pool takes several GB
                v_s = build_variants(model, probe=X_s, emulated=False, compile_=False, accel=(s <= 128), log=log)
                acc_s = T.field_accuracy(ds, v_s, X_s, Y_s)
                fl, fl_fft = B.flops_per_sample(model, tuple(X_s.shape[1:]))
                bs = proto["res_sweep_batch"]
                if "resolution" in a.stages:
                    for r in bench.run(v_s, X_s, [bs], case=f"{ds.name}{s}"):
                        peak = pk32 if r["variant"].startswith("fp32") else pkh
                        achieved = (fl + fl_fft) * bs / (r["p50_ms"] * 1e-3) / 1e12
                        r.update(res=s, rel_l2=acc_s[r["variant"]]["rel_l2_mean"], GFLOP_per_sample=(fl + fl_fft) / 1e9,
                                 TFLOPs_achieved=achieved, pct_of_peak=100 * achieved / peak)
                        res_rows.append(r)
                if "profile" in a.stages:
                    for name in [n for n in v_s if "+" not in n]:
                        sh = B.profile_shares(v_s[name][0], B.make_batch(X_s, bs).to(DEV))
                        prof_rows.append(dict(gpu=tag, res=s, variant=name, **{k: round(v, 1) for k, v in sh.items()}))
                v_s = None
                free_gpu()
            if res_rows:
                run.save_table("resolution", res_rows)
            if prof_rows:
                run.save_table("profile", pd.DataFrame(prof_rows).fillna(0))

        run.save_meta(errors=bench.errors)
        run.finish("ok" if not bench.errors else "ok_with_errors", summary)
        log(f"done: {run.dir}")
        return True
    except Exception as e:
        log("FAILED: " + "".join(traceback.format_exception(type(e), e, e.__traceback__)))
        run.finish("failed", dict(summary, error=str(e).splitlines()[0][:200]))
        return False


def main():
    a = parse()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from fnobench.env import default_work_dir
    a.work = a.work or default_work_dir()
    a.out = a.out or os.path.join(a.work, "results")
    os.makedirs(a.work, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)

    # True idle is measured once, BEFORE any computation on the GPU, then passed to each seed's process.
    from fnobench.bench import PROTOCOL_FULL, PROTOCOL_QUICK
    from fnobench.energy import gpu_info, gpu_tag, measure_true_idle
    proto = PROTOCOL_QUICK if a.quick else PROTOCOL_FULL
    idle_source = os.environ.get("FNOBENCH_IDLE_SOURCE", "parent process")   # inherited by child processes
    if a.idle_w is None:
        idle_w, idle_ps, idle_source = runtime_idle(proto, a.quick)
    else:
        idle_w, idle_ps = a.idle_w, a.idle_pstate
    os.environ["FNOBENCH_IDLE_SOURCE"] = idle_source
    gpu = gpu_info(idle_w)
    tag = gpu_tag(gpu)
    seeds = a.seeds if a.seeds is not None else [a.seed if a.seed is not None else 0]

    if len(seeds) == 1:
        print(f"GPU {gpu.get('name', gpu['device'])} | true idle {idle_w:.1f} W (P{idle_ps}) | work {a.work}", flush=True)
        ok = one_run(a, seeds[0], idle_w, idle_ps, gpu, tag)
        sys.exit(0 if ok else 1)

    # Several seeds: one fresh process per seed, so that no state (compiled graphs, CUDA Graph pools,
    # profiler hooks, allocator fragmentation) carries over from one seed to the next.
    import subprocess
    print(f"GPU {gpu.get('name', gpu['device'])} | true idle {idle_w:.1f} W (P{idle_ps}) | {len(seeds)} seeds, "
          f"one process each | work {a.work}", flush=True)
    base = [sys.executable, os.path.abspath(__file__), "--data", a.data, "--model", a.model,
            "--data-seed", str(a.data_seed), "--stages", *a.stages, "--work", a.work, "--out", a.out,
            "--idle-w", repr(idle_w)] + (["--idle-pstate", str(idle_ps)] if idle_ps is not None else [])
    for flag in ["quick", "no_train", "retrain_reference"]:
        if getattr(a, flag):
            base.append("--" + flag.replace("_", "-"))
    if a.hf_repo:
        base += ["--hf-repo", a.hf_repo]
    ok = [subprocess.run(base + ["--seed", str(s)]).returncode == 0 for s in seeds]
    print(f"{sum(ok)}/{len(ok)} runs succeeded; index: {os.path.join(a.out, 'index.csv')}")
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
