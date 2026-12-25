"""Create machine-readable versions of Tables I–VI directly from the selected run."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from check import metrics
from aloha_direct3d_study import rel


def tables(mode):
    root = Path(__file__).resolve().parents[1] / "results" / mode
    dest = root / "tables"
    dest.mkdir(exist_ok=True)
    trials = pd.read_csv(root / "direct3d_trials.csv")
    cal = pd.read_csv(root / "calibration.csv")
    winners = cal.loc[
        cal.groupby("Method", sort=False).ValidationError.idxmin()
    ].set_index("Method")
    names = {"ALOHA": "ALOHA", "l1": "L1-CS", "tv": "TV-CS", "l1tv": "L1-TV-CS"}
    winners.rename(index=names, inplace=True)
    p = winners.Parameter.to_dict()
    with np.load(root / "representative_40pct_recons.npz") as data:
        floor = rel(data["J"], data["Jband"])
        n = data["mask"].shape[0]
        m = len(data["x"])
    first = trials.iloc[0]
    settings = {
        "Spatial side": m,
        "Fourier half-band": n // 2,
        "Fourier side": n,
        "Sampling fractions": list(trials.Sampling.unique().tolist()),
        "Masks per rate": trials.Trial.nunique(),
        "Noise": first.Noise,
        "Patch side": 3,
        "Rank": p["ALOHA"],
        "Penalty": 2,
        "ALOHA iterations": first.ALOHAIterations,
        "Measured weight": 0.995,
        "L1 weight": p["L1-CS"],
        "TV weight": p["TV-CS"],
        "Joint weights": p["L1-TV-CS"],
        "CS iterations": first.CSIterations,
        "Calibration steps (ALOHA, CS)": "9, 28",
        "Maximum inner TV steps": 5,
        "Full-band RelL2": floor,
    }
    pd.DataFrame(settings.items(), columns=["Setting", "Value"]).to_csv(
        dest / "I_settings.csv", index=False
    )
    summary = trials.groupby(["Sampling", "Method"])[
        ["RelL2", "PSNRdB", "NMSE", "Seconds"]
    ].agg(["mean", "std"])
    summary.columns = ["_".join(x) for x in summary.columns]
    summary.to_csv(root / "summary.csv")
    summary.drop("Zero-fill", level=1).iloc[:, :4].to_csv(dest / "II_sampling.csv")
    cost = (
        summary.loc[0.4]
        .loc[["Zero-fill", "L1-CS", "TV-CS", "L1-TV-CS", "ALOHA"]]
        .copy()
    )
    cost["Parameter"] = cost.index.map(p).fillna("-")
    cost["Iterations"] = [0] + [first.CSIterations] * 3 + [first.ALOHAIterations]
    cost.to_csv(dest / "III_accuracy_runtime.csv")
    components = pd.read_csv(root / "representative_40pct_component_metrics.csv")
    components.pivot(index="Method", columns="Component", values="RelL2").loc[
        ["Full-band", *cost.index]
    ].to_csv(dest / "IV_components.csv")
    metrics(root, trials).to_csv(dest / "V_statistics.csv", index=False)
    winners.to_csv(dest / "VI_validation.csv")
    print("Tables saved in", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["iter42"])
    tables(parser.parse_args().mode)
