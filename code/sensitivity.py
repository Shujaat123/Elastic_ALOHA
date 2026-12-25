"""Recompute the shorter ALOHA run on the 20 fixed acquisition pairs."""
from reproduce import ROOT, np, pd, study
from seeds import mask_seed, NOISE_OFFSET


def compare():
    out = ROOT / "results" / "iter42"
    if not (out / "iterate_selection.csv").exists():
        raise SystemExit("Run python run.py first to create the 42-step results.")
    selected = pd.read_csv(out / "iterate_selection.csv")
    cal = pd.read_csv(out / "calibration.csv")
    ranks = cal[cal.Method == "ALOHA"]
    rank = int(ranks.loc[ranks.ValidationError.idxmin(), "Parameter"])
    transform = study.LowFreqDFT(41, 10)
    _, source = study.source3d(41)
    up, us = study.ps_project(transform.fwd(source))
    errors = []
    for row in selected.itertuples():
        seed = mask_seed(row.Sampling, row.Trial)
        mask = study.make_sym_mask(21, row.Sampling, seed)
        pn, sn = study.add_ps_noise(up, us, .05, seed + NOISE_OFFSET)
        data = np.zeros_like(up)
        data[:, mask] = (pn + sn)[:, mask]
        estimate = study.aloha_multi(data, mask, p=3, rank=rank, mu=2, iters=12, dw=.995)
        errors.append(study.rel(source, transform.adj(estimate)))
    selected["Selected12"] = errors
    summary = selected.rename(columns={"RelL2":"Selected42", "LastRelL2":"Final42"})
    values = summary.groupby("Sampling")[["Selected12","Selected42","Final42"]].mean()
    summary.to_csv(out / "sensitivity_trials.csv", index=False)
    values.to_csv(out / "sensitivity_means.csv")
    print(values)
    np.testing.assert_allclose(values.Selected12, [.4922,.3130,.1553,.1311], atol=.00005, rtol=0)


if __name__ == "__main__":
    compare()
