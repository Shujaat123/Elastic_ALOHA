import numpy as np, pandas as pd, math
from skimage.restoration import denoise_tv_chambolle


# ---------- direct 3D extension of supplied 2D source ----------
def source3d(M=41):
    x = np.arange(M) / M - 0.5
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    r2 = X * X + Y * Y + Z * Z
    J1 = np.exp(-200 * ((X - 0.01) ** 2 + (Y - 0.12) ** 2 + Z**2)) - 100 * (
        Y**2 - X**2
    ) * np.exp(-90 * r2)
    J2 = 1500 * X**2 * Y * np.exp(-50 * r2)
    J3 = 1500 * X**2 * Z * np.exp(-50 * r2)
    return x, np.stack([J1, J2, J3])


class LowFreqDFT:
    def __init__(self, M, N):
        self.M = M
        self.N = N
        self.n = 2 * N + 1
        self.x = np.arange(M) / M - 0.5
        ell = np.arange(-N, N + 1)
        self.ell = ell
        self.E = np.exp(-2j * np.pi * ell[:, None] * self.x[None, :]) / np.sqrt(M)

    def fwd1(self, X):
        E = self.E
        # sequential contractions, axes restored as (kx,ky,kz)
        A = np.tensordot(E, X, axes=(1, 0))  # n,M,M
        B = np.tensordot(E, A, axes=(1, 1)).transpose(1, 0, 2)  # n,n,M
        C = np.tensordot(E, B, axes=(1, 2)).transpose(1, 2, 0)  # n,n,n
        return C

    def adj1(self, C):
        EH = self.E.conj().T
        A = np.tensordot(EH, C, axes=(1, 0))  # M,n,n
        B = np.tensordot(EH, A, axes=(1, 1)).transpose(1, 0, 2)  # M,M,n
        X = np.tensordot(EH, B, axes=(1, 2)).transpose(1, 2, 0)  # M,M,M
        return X

    def fwd(self, J):
        return np.stack([self.fwd1(J[c]) for c in range(J.shape[0])])

    def adj(self, C):
        return np.stack([self.adj1(C[c]).real for c in range(C.shape[0])])


# ---------- elastic P/S physics ----------
def ps_project(C):
    Cn, n, _, _ = C.shape
    N = (n - 1) // 2
    k = np.arange(-N, N + 1)
    KX, KY, KZ = np.meshgrid(k, k, k, indexing="ij")
    mag = np.sqrt(KX * KX + KY * KY + KZ * KZ).astype(float)
    c = N
    mag[c, c, c] = 1
    kh = np.stack([KX / mag, KY / mag, KZ / mag])
    kh[:, c, c, c] = np.array([1.0, 0.0, 0.0])
    dot = np.sum(kh * C, axis=0)
    Up = kh * dot
    Us = C - Up
    # At DC projection direction is arbitrary; sum still C.
    return Up, Us


def add_ps_noise(Up, Us, level, seed):
    if level <= 0:
        return Up.copy(), Us.copy()
    rng = np.random.default_rng(seed)

    def add(U):
        amp = np.sqrt(np.sum(np.abs(U) ** 2, axis=0))
        phase = 2 * np.pi * rng.random(U.shape)
        # same magnitude scale as supplied 2D code, independent complex directions/components
        radial = 2 * rng.random(U.shape) - 1
        return U + level * amp[None] * radial * np.exp(1j * phase)

    return add(Up), add(Us)


# ---------- symmetric masks ----------
def make_sym_mask(n, rate, seed):
    rng = np.random.default_rng(seed)
    mask = np.zeros((n, n, n), bool)
    c = n // 2
    mask[c, c, c] = True
    ids = np.arange(n**3)
    mir = n**3 - 1 - ids
    rep = ids < mir
    a = ids[rep]
    b = mir[rep]
    order = rng.permutation(len(a))
    a = a[order]
    b = b[order]
    npairs = min(len(a), round(rate * (n**3 - 1) / 2))
    flat = mask.ravel()
    flat[a[:npairs]] = True
    flat[b[:npairs]] = True
    return mask


def split_sym_mask(mask, val_frac=0.12, seed=123):
    n = mask.shape[0]
    rng = np.random.default_rng(seed)
    ids = np.flatnonzero(mask.ravel())
    mir = n**3 - 1 - ids
    reps = ids[ids < mir]
    rng.shuffle(reps)
    nv = max(1, round(val_frac * len(reps)))
    val_rep = reps[:nv]
    val_ids = np.r_[val_rep, n**3 - 1 - val_rep]
    val = np.zeros_like(mask).ravel()
    val[val_ids] = True
    val = val.reshape(mask.shape)
    train = mask & ~val
    train[n // 2, n // 2, n // 2] = True
    val[n // 2, n // 2, n // 2] = False
    return train, val


# ---------- 3D ALOHA ----------
def sym3(X):
    return 0.5 * (X + np.conj(X[::-1, ::-1, ::-1]))


def hank3(X, p=3):
    n = X.shape[0]
    o = n - p + 1
    H = np.empty((o**3, p**3), complex)
    q = 0
    for a in range(p):
        for b in range(p):
            for c in range(p):
                H[:, q] = X[a : a + o, b : b + o, c : c + o].reshape(-1, order="F")
                q += 1
    return H


def dehank3(H, n, p=3):
    o = n - p + 1
    X = np.zeros((n, n, n), complex)
    W = np.zeros((n, n, n))
    q = 0
    for a in range(p):
        for b in range(p):
            for c in range(p):
                blk = H[:, q].reshape((o, o, o), order="F")
                X[a : a + o, b : b + o, c : c + o] += blk
                W[a : a + o, b : b + o, c : c + o] += 1
                q += 1
    return X / W


def aloha_single(Y, mask, p=3, rank=10, mu=2, iters=10, dw=0.99, init=None, trace=None):
    n = Y.shape[0]
    Y = sym3(Y)
    scale = np.max(np.abs(Y[mask]))
    scale = scale if scale > 1e-12 else 1.0
    Y = Y / scale
    X = Y.copy() if init is None else sym3(init / scale)
    X[mask] = Y[mask]
    H = hank3(X, p)
    U0, s, Vh = np.linalg.svd(H, full_matrices=False)
    r = min(rank, len(s))
    R = np.diag(np.sqrt(np.maximum(s[:r], 0)))
    U = U0[:, :r] @ R
    V = Vh.conj().T[:, :r] @ R
    Lam = np.zeros_like(H)
    I = np.eye(r)
    prev = X.copy()
    best = X.copy()
    bs = np.inf
    for it in range(iters):
        X = sym3(dehank3(U @ V.conj().T - Lam, n, p))
        X[mask] = dw * Y[mask] + (1 - dw) * X[mask]
        X = sym3(X)
        Hx = hank3(X, p)
        U = mu * (Hx + Lam) @ V @ np.linalg.inv(I + mu * (V.conj().T @ V))
        V = mu * (Hx + Lam).conj().T @ U @ np.linalg.inv(I + mu * (U.conj().T @ U))
        res = Hx - U @ V.conj().T
        Lam += res
        primal = np.linalg.norm(res) / max(np.linalg.norm(Hx), 1e-12)
        chg = np.linalg.norm(X - prev) / max(np.linalg.norm(prev), 1e-12)
        prev = X.copy()
        data = np.linalg.norm(X[mask] - Y[mask]) / max(np.linalg.norm(Y[mask]), 1e-12)
        score = primal + 0.5 * chg + 2 * data
        if score < bs:
            bs = score
            best = X.copy()
            chosen = it + 1
    if trace is not None:
        trace.append((chosen, X * scale))
    return best * scale


def aloha_multi(Y, mask, **kw):
    return np.stack(
        [
            aloha_single(
                Y[c],
                mask,
                init=None if kw.get("init") is None else kw["init"][c],
                **{k: v for k, v in kw.items() if k != "init"}
            )
            for c in range(Y.shape[0])
        ]
    )


# ---------- CS on high-res spatial grid ----------
def soft(x, t):
    mag = np.abs(x)
    return np.maximum(0, 1 - t / np.maximum(mag, 1e-12)) * x


def cs_recon(Y, mask, A, kind, lam1=0, lamtv=0, iters=45):
    C = Y.shape[0]
    out = []
    for c in range(C):
        x = A.adj1(Y[c]).real
        z = x.copy()
        t = 1.0
        for _ in range(iters):
            Az = A.fwd1(z)
            R = np.zeros_like(Az)
            R[mask] = Az[mask] - Y[c][mask]
            v = z - A.adj1(R).real
            if kind in ("l1", "l1tv"):
                v = soft(v, lam1).real
            if kind in ("tv", "l1tv"):
                v = denoise_tv_chambolle(
                    v, weight=lamtv, channel_axis=None, max_num_iter=5
                )
            t2 = (1 + math.sqrt(1 + 4 * t * t)) / 2
            z2 = v + ((t - 1) / t2) * (v - x)
            x = v
            z = z2
            t = t2
        out.append(x)
    return np.stack(out)


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(a)


def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    peak = a.max() - a.min()
    return 20 * np.log10(peak) - 10 * np.log10(max(mse, 1e-18))


def val_coeff(Cpred, Y, val):
    return np.linalg.norm((Cpred - Y)[:, val]) / max(np.linalg.norm(Y[:, val]), 1e-12)


# ---------- calibrate all parameters on held-out measured coefficients ----------
def calibrate(Up, Us, A, out, rate=0.4, noise=0.05, seed=91827):
    mask = make_sym_mask(A.n, rate, seed)
    Upn, Usn = add_ps_noise(Up, Us, noise, seed + 1)
    Cn = Upn + Usn
    Y = np.zeros_like(Cn)
    Y[:, mask] = Cn[:, mask]
    tr, va = split_sym_mask(mask, 0.12, seed + 2)
    Ytr = np.zeros_like(Y)
    Ytr[:, tr] = Y[:, tr]
    picks = {}
    details = []
    # ALOHA rank
    for r in [6, 8, 10, 12, 14, 16, 18]:
        Chat = aloha_multi(Ytr, tr, p=3, rank=r, mu=2, iters=9, dw=0.995)
        s = val_coeff(Chat, Y, va)
        details.append(("ALOHA", r, s))
    picks["rank"] = min([x for x in details if x[0] == "ALOHA"], key=lambda x: x[2])[1]
    # CS lambdas
    for kind, vals in [
        ("l1", [0.001, 0.002, 0.004, 0.008, 0.016]),
        ("tv", [0.001, 0.002, 0.004, 0.008, 0.016]),
    ]:
        sc = []
        for lm in vals:
            rec = cs_recon(
                Ytr,
                tr,
                A,
                kind,
                lam1=lm if kind == "l1" else 0,
                lamtv=lm if kind == "tv" else 0,
                iters=28,
            )
            Cp = A.fwd(rec)
            s = val_coeff(Cp, Y, va)
            sc.append((lm, s))
            details.append((kind, lm, s))
        picks[kind] = min(sc, key=lambda x: x[1])[0]
    combos = [
        (0.001, 0.002),
        (0.002, 0.002),
        (0.002, 0.004),
        (0.004, 0.004),
        (0.002, 0.008),
        (0.004, 0.008),
    ]
    sc = []
    for l1, ltv in combos:
        rec = cs_recon(Ytr, tr, A, "l1tv", l1, ltv, iters=28)
        s = val_coeff(A.fwd(rec), Y, va)
        sc.append(((l1, ltv), s))
        details.append(("l1tv", (l1, ltv), s))
    picks["l1tv"] = min(sc, key=lambda x: x[1])[0]
    pd.DataFrame(details, columns=["Method", "Parameter", "ValidationError"]).to_csv(
        out / "calibration.csv", index=False
    )
    return picks
