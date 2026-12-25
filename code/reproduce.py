"""Run the calibration and all matched mask and noise trials."""

import os

for k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[k] = "1"
os.environ["MPLBACKEND"] = "Agg"
from time import perf_counter
import platform, sys
import numpy as np
import pandas as pd
import scipy, skimage, matplotlib
import aloha_direct3d_study as study
from seeds import CALIBRATION_SEED, NOISE_OFFSET, mask_seed

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(mode):
    cs_steps, aloha_steps = (42, 42)
    OUT = ROOT / "results" / mode
    OUT.mkdir(exist_ok=True, parents=True)
    versions = [platform.platform(), platform.processor(), sys.version]
    versions += [
        f"{m.__name__} {m.__version__}" for m in (np, pd, scipy, skimage, matplotlib)
    ]
    (OUT / "environment.txt").write_text("\n".join(versions) + "\n", encoding="utf8")
    A = study.LowFreqDFT(41, 10)
    x, J = study.source3d(41)
    C = A.fwd(J)
    Up, Us = study.ps_project(C)
    band = A.adj(C)
    print("Calibrating on 23 candidates...", flush=True)
    p = study.calibrate(Up, Us, A, OUT, seed=CALIBRATION_SEED)
    print("Calibration", p, flush=True)
    print("Band error", study.rel(J, band), flush=True)
    traces = []
    masks = {}
    rows = []
    for rate in (0.2, 0.3, 0.4, 0.5):
        for trial in range(1, 6):
            seed = mask_seed(rate, trial)
            mask = study.make_sym_mask(A.n, rate, seed)
            masks[f"rate{round(rate*100)}_trial{trial}"] = mask
            pn, sn = study.add_ps_noise(Up, Us, 0.05, seed + NOISE_OFFSET)
            Y = np.zeros_like(C)
            Y[:, mask] = (pn + sn)[:, mask]
            trace = []
            jobs = [
                ("Zero-fill", "zero", lambda: A.adj(Y)),
                (
                    "L1-CS",
                    "l1",
                    lambda: study.cs_recon(
                        Y, mask, A, "l1", lam1=p["l1"], iters=cs_steps
                    ),
                ),
                (
                    "TV-CS",
                    "tv",
                    lambda: study.cs_recon(
                        Y, mask, A, "tv", lamtv=p["tv"], iters=cs_steps
                    ),
                ),
                (
                    "L1-TV-CS",
                    "l1tv",
                    lambda: study.cs_recon(
                        Y, mask, A, "l1tv", *p["l1tv"], iters=cs_steps
                    ),
                ),
                (
                    "ALOHA",
                    "aloha",
                    lambda: A.adj(
                        study.aloha_multi(
                            Y,
                            mask,
                            p=3,
                            rank=p["rank"],
                            mu=2,
                            iters=aloha_steps,
                            dw=0.995, trace=trace,
                        )
                    ),
                ),
            ]
            results = {}
            for name, key, solve in jobs:
                start = perf_counter()
                rec = solve()
                seconds = perf_counter() - start
                results[key] = rec
                error = study.rel(J, rec)
                rows.append(
                    dict(
                        Sampling=rate,
                        Trial=trial,
                        Noise=0.05,
                        Method=name,
                        RelL2=error,
                        PSNRdB=study.psnr(J, rec),
                        NMSE=error**2,
                        Seconds=seconds,
                        CSIterations=cs_steps,
                        ALOHAIterations=aloha_steps,
                        MaskSeed=seed,
                        NoiseSeed=seed + NOISE_OFFSET,
                        Observed=int(mask.sum()),
                    )
                )
            final = A.adj(np.stack([item[1] for item in trace]))
            traces.append([rate, trial, error, study.rel(J, final), *[item[0] for item in trace]])
            if rate == 0.4 and trial == 1:
                np.savez_compressed(
                    OUT / "representative_40pct_recons.npz",
                    J=J,
                    Jband=band,
                    x=x,
                    mask=mask,
                    **results,
                )
                arrays = [("Full-band", band)] + [
                    (name, results[key]) for name, key, _ in jobs
                ]
                pd.DataFrame(
                    [
                        (name, "J" + str(c + 1), study.rel(J[c], v[c]))
                        for name, v in arrays
                        for c in range(3)
                    ],
                    columns=["Method", "Component", "RelL2"],
                ).to_csv(
                    OUT / "representative_40pct_component_metrics.csv", index=False
                )
            print(f"{rate:.0%}, trial {trial}, ALOHA {error:.8f}", flush=True)
    pd.DataFrame(traces, columns=["Sampling","Trial","RelL2","LastRelL2","J1","J2","J3"]).to_csv(
        OUT / "iterate_selection.csv", index=False)
    np.savez_compressed(OUT / "masks.npz", **masks)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "direct3d_trials.csv", index=False)
    summary = df.groupby(["Sampling", "Method"])[
        ["RelL2", "PSNRdB", "NMSE", "Seconds"]
    ].agg(["mean", "std"])
    summary.columns = ["_".join(t) for t in summary.columns]
    summary.to_csv(OUT / "summary.csv")
    print(summary.loc[0.4].to_string())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["iter42"])
    run(parser.parse_args().mode)
