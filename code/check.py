"""Check completed runs against fixed, independent records. Read results without editing the reference files."""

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
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, rankdata


def holm(p):
    """Step-down Holm adjustment, returned in input order."""
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate(np.asarray(p)[order] * np.arange(len(p), 0, -1))
    )
    return adjusted


import aloha_direct3d_study as s
from seeds import mask_seed, CALIBRATION_SEED

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference"


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def metrics(out, df):
    p = df.pivot(index=["Sampling", "Trial"], columns="Method", values="RelL2")
    methods = ["ALOHA", "L1-CS", "TV-CS", "L1-TV-CS"]
    f = friedmanchisquare(*[p[k] for k in methods])
    rows = [
        dict(
            Comparison="4 methods",
            Statistic=f.statistic,
            RawP=f.pvalue,
            EffectValue=f.statistic / (3 * len(p)),
        )
    ]
    for m in methods[1:]:
        delta = p[m] - p.ALOHA
        w = wilcoxon(delta, method="exact", alternative="two-sided")
        ranks = rankdata(abs(delta))
        rows.append(
            dict(
                Comparison="ALOHA vs " + m,
                Statistic=w.statistic,
                RawP=w.pvalue,
                EffectValue=(np.sign(delta) * ranks).sum() / ranks.sum(),
                ALOHA_Wins=(delta > 0).sum(),
            )
        )
    for row, h in zip(rows[1:], holm([r["RawP"] for r in rows[1:]])):
        row["HolmP"] = h
    stats = pd.DataFrame(rows)
    stats.to_csv(out / "statistics.csv", index=False)
    return stats


def check(mode):
    out = ROOT / "results" / mode
    notes = []

    def compare(label, x, y, tol=1.0e-9):
        np.testing.assert_allclose(
            x, y, atol=tol, rtol=0, equal_nan=True, err_msg=label
        )
        err = np.nanmax(np.abs(np.asarray(x, dtype=float) - np.asarray(y, dtype=float)))
        notes.append(f"{label}   max absolute difference {err:.4g}")

    def get(path, idx):
        return pd.read_csv(path).set_index(idx, verify_integrity=True).sort_index()

    idx = ["Sampling", "Trial", "Method"]
    df = get(out / "direct3d_trials.csv", idx)
    base = get(REF / "expected42.csv", idx)
    require(len(df) == 100 and df.index.equals(base.index), "Trial keys")
    require((df.CSIterations == 42).all() and (df.ALOHAIterations == 42).all(), "Iteration budgets")
    require((df.Seconds > 0).all(), "Timers")
    for col in ["RelL2", "PSNRdB", "Noise", "MaskSeed", "NoiseSeed"]:
        compare("100 rows " + col, df[col], base[col])
    compare("NMSE", df.NMSE, df.RelL2**2)
    keys = ["Sampling", "Trial"]
    trace = get(out / "iterate_selection.csv", keys)
    target = get(REF / "selection42.csv", keys)
    require(trace.index.equals(target.index), "Trial pairing")
    compare("Iterate selections and errors", trace[target.columns], target)
    cal = get(out / "calibration.csv", ["Method", "Parameter"])
    target = get(REF / "calibration_full.csv", ["Method", "Parameter"])
    require(len(cal) == 23 and cal.index.equals(target.index), "Calibration keys")
    compare("23 calibration errors", cal.ValidationError, target.ValidationError)
    stats = metrics(out, df.reset_index())
    d = np.load(out / "representative_40pct_recons.npz")
    example = df.loc[(0.4, 1)]
    for name, k in [
        ("Zero-fill", "zero"),
        ("L1-CS", "l1"),
        ("TV-CS", "tv"),
        ("L1-TV-CS", "l1tv"),
        ("ALOHA", "aloha"),
    ]:
        compare(
            name + " representative error",
            s.rel(d["J"], d[k]),
            example.loc[name, "RelL2"],
        )
    components = get(out / "representative_40pct_component_metrics.csv", ["Method","Component"])
    require(len(components) == 18, "Component count")
    for method, key in [("Full-band","Jband"),("Zero-fill","zero"),("L1-CS","l1"),("TV-CS","tv"),("L1-TV-CS","l1tv"),("ALOHA","aloha")]:
        errors = [s.rel(d["J"][i], d[key][i]) for i in range(3)]
        compare(method + " component errors", components.loc[method].RelL2, errors)
    compare("Friedman statistic", stats.Statistic.iloc[0], 48.66)
    compare("Paired wins", stats.ALOHA_Wins.iloc[1:], [19,20,16])
    compare("Adjusted p-values", stats.HolmP.iloc[1:], [7.62939453125e-6, 5.7220458984375e-6, 0.0042209625244140625])
    rng = np.random.default_rng(44)
    A = s.LowFreqDFT(41, 10)

    def rand(n):
        return rng.normal(size=(n,) * 3) + 1j * rng.normal(size=(n,) * 3)

    v, q = rand(41), rand(21)
    a = np.vdot(A.fwd1(v), q)
    b = np.vdot(v, A.adj1(q))
    compare("DFT adjoint relative difference", abs(a - b) / abs(a), 0, 1e-11)
    compare("Fourier round trip", abs(A.fwd1(A.adj1(q)) - q), 0, 1e-11)
    compare("Hankel round trip", abs(s.dehank3(s.hank3(q), 21) - q), 0, 1e-11)
    C = A.fwd(d["J"])
    u, w = s.ps_project(C)
    compare("P/S sum", abs(u + w - C), 0, 1e-11)
    compare("P/S orthogonality", abs((u.conj() * w).sum(axis=0)), 0, 1e-11)
    masks = np.load(out / "masks.npz")
    for r, t in df.index.droplevel("Method").unique():
        m = s.make_sym_mask(21, r, mask_seed(r, t))
        require(np.array_equal(masks[f"rate{round(r*100)}_trial{t}"], m), "Saved mask")
        require(
            np.array_equal(m, m[::-1, ::-1, ::-1]) and m[10, 10, 10],
            "Mask symmetry or mean",
        )
    m = s.make_sym_mask(21, 0.4, CALIBRATION_SEED)
    train, val = s.split_sym_mask(m, 0.12, CALIBRATION_SEED + 2)
    require(
        not (train & val).any()
        and np.array_equal(train | val, m)
        and np.array_equal(val, val[::-1, ::-1, ::-1]),
        "Calibration split",
    )
    notes.extend(
        [
            "All 20 masks symmetric. Calibration pairs disjoint.",
            f'Central slice coordinate {d["x"][20]:.12g}',
            f"Mean mode norm / retained spectrum norm {np.linalg.norm(C[:,10,10,10])/np.linalg.norm(C):.8g}",
        ]
    )
    msg = "PASS " + mode + "\n" + "\n".join(notes) + "\n"
    (out / "checks.txt").write_text(msg, encoding="utf8")
    print(msg)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["iter42"])
    check(parser.parse_args().mode)
