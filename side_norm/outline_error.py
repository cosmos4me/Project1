"""The reading error of the robot's outline, measured without the ground truth.

A contour sample's distance to the observed edge has a part common to ONE SIDE of a link's outline in a photo (sd tau) and a
part that averages out along the outline (variance b s^2 / length).  From the samples at the fit's estimate, `measure` gives
  s          per camera: the scale of the distances left, (mask outline, colour edge), as unihec.fine.refine.scales
  b_e, b_m   how many outline pixels err together (one value for all cameras; colour edge, mask outline)
  tau_e/_m   the size of a side's common error for [external cameras, cameras on the hand], px
  P_e, P_m   the penalty of a side's common amount in L's units: b / tau^2 (mask: times its weight)

A side: the samples of one link whose normals lie in one quarter about the link's main normal direction.  Parts that move
together (no arm joint between them, e.g. the gripper and link 7) are one link.  A sample dict d of a photo holds r (mask),
e, eok (edge), ds, h, uv, G [n, 6 + joints], n (normal), body, as unihec.fine.refine.ContourViews.evaluate returns them."""
import math

import numpy as np
import torch

HUBER, S_FLOOR, MASK_W = 0.5, 0.25, 0.3            # FineConfig: huber_c, q0, mask_w
SHIFT_PRI = np.array([1.0, 4.0, 1.0])              # 1 / sd^2 of L's per-camera constants delta, kappa, delta_E
POSE_PRI = np.r_[[1 / 0.2 ** 2] * 3, [1 / math.radians(20) ** 2] * 3]
SD_DQ = math.radians(0.3)                          # the joint offsets' prior sd in the fine stage
LENGTHS = np.array([8, 16, 32, 64, 128, 256])      # px: the pieces of outline averaged over
N_UNIT, QUARTER = 64, math.pi / 2                  # 4 sides x at most 16 links
MIN_ROWS = 16                                      # FineConfig.min_px


def links_of(moved, n_arm: int = 7):
    """body -> link: how many arm joints move it (moved [joints, bodies], unihec.info.exact.exact_mesh)"""
    return np.asarray(moved)[:n_arm].sum(0).astype(int)


def sides(n, ds, link):
    """[n samples] -> 4 link + side (torch): n [., 2] outward normals, ds lengths, link the samples' links"""
    def z(v):
        return torch.zeros(N_UNIT // 4, dtype=ds.dtype, device=ds.device).index_add_(0, link, v)
    th = 0.5 * torch.atan2(2 * z(ds * n[:, 0] * n[:, 1]), z(ds * (n[:, 0] ** 2 - n[:, 1] ** 2)))[link]
    a = torch.atan2(-torch.sin(th) * n[:, 0] + torch.cos(th) * n[:, 1], torch.cos(th) * n[:, 0] + torch.sin(th) * n[:, 1])
    return 4 * link + torch.remainder(torch.round(a / QUARTER), 4).long()


def _rows(d, n_j):
    """the two channels of a photo: (Jacobian [n, 9 + n_j] over pose, constants, offsets; distance; length; weight)"""
    G = np.asarray(d["G"], float)
    J = np.zeros((len(G), 9 + n_j)); J[:, :6] = G[:, :6]; J[:, 9:] = G[:, 6:6 + n_j] if G.shape[1] > 6 else 0
    Jm, Je, ds, ok = J.copy(), J, np.asarray(d["ds"], float), np.asarray(d["eok"], bool)
    Jm[:, 6] = 1; Jm[:, 7] = np.asarray(d["h"], float); Je[:, 8] = 1
    return [(Jm, np.asarray(d["r"], float), ds, MASK_W), (Je[ok], np.asarray(d["e"], float)[ok], ds[ok], 1.0)]


def _scale(t, ds):
    return math.sqrt((np.sum(ds * np.abs(t)) / ds.sum()) ** 2 + S_FLOOR ** 2)


def _huber(t):
    return np.minimum(HUBER / np.maximum(np.abs(t), 1e-9), 1)


def _ix(c, C, N):
    return np.r_[np.arange(9 * c, 9 * c + 9), np.arange(9 * C, N)]


def _refit(cams, n_j, n_it=8):
    """the samples with r, e after the best small common change of all cameras, their constants and the joint offsets: what is
    left is reading error (after a first fit with the offsets held at 0 their effect is not)"""
    C = len(cams); N = 9 * C + n_j; R = [[_rows(d, n_j) for d in V] for V in cams]; x = np.zeros(N)
    for _ in range(n_it):
        H, b = np.zeros((N, N)), np.zeros(N)
        for c in range(C):
            ix = _ix(c, C, N)
            for rows in R[c]:
                for J, t, ds, mw in rows:
                    if len(t) < MIN_ROWS:
                        continue
                    u = t - J @ x[ix]; w = mw * ds * _huber(u) / _scale(u, ds) ** 2
                    H[np.ix_(ix, ix)] += (J * w[:, None]).T @ J; b[ix] += J.T @ (w * t)
            H[range(9 * c, 9 * c + 6), range(9 * c, 9 * c + 6)] += POSE_PRI
            H[range(9 * c + 6, 9 * c + 9), range(9 * c + 6, 9 * c + 9)] += SHIFT_PRI
        H[range(9 * C, N), range(9 * C, N)] += 1 / SD_DQ ** 2; x = np.linalg.solve(H, b)
    out = []
    for c in range(C):
        ix = _ix(c, C, N); o = []
        for d, rows in zip(cams[c], R[c]):
            e = np.array(d["e"], float); e[np.asarray(d["eok"], bool)] = rows[1][1] - rows[1][0] @ x[ix]
            o.append(dict(d, r=rows[0][1] - rows[0][0] @ x[ix], e=e))
        out.append(o)
    return out


def _pieces(d, link, rng, n_pick=20):
    """a photo's edge distances averaged over pieces of one side of growing length: [(length index, mean^2, s^2 / length)]"""
    ok = np.asarray(d["eok"], bool); t, ds = np.asarray(d["e"], float)[ok], np.asarray(d["ds"], float)[ok]
    n, uv, q, o = np.asarray(d["n"], float)[ok], np.asarray(d["uv"], float)[ok], link[np.asarray(d["body"])[ok]], []
    if len(t) < 40:
        return o
    s = _scale(t, ds); w = ds * _huber(t) / s ** 2; X = np.c_[n, np.ones(len(t))]
    g = np.linalg.solve((X * w[:, None]).T @ X + 1e-9 * np.eye(3), (X * w[:, None]).T @ t)
    r = np.clip(t - X @ g, -HUBER, HUBER)              # the photo's constant shift and thickness out
    for l in np.unique(q):
        i = np.flatnonzero(q == l)
        if ds[i].sum() < 40:
            continue
        for a in rng.choice(i, n_pick, p=ds[i] / ds[i].sum()):
            D = np.sqrt(((uv[i] - uv[a]) ** 2).sum(1)); D = np.where(n[i] @ n[a] > .5, D, 1e9)
            od = np.argsort(D); cl = np.cumsum(ds[i][od])
            for m, L in enumerate(LENGTHS):
                k = od[:np.searchsorted(cl, L) + 1]; k = k[D[k] < 1.2 * L + 3]; Lr = ds[i][k].sum()
                if .7 * L < Lr < 1.45 * L:
                    o.append((m, float(np.average(r[i][k], weights=ds[i][k])) ** 2, s * s / Lr))
    return o


def _neighbours(cams, links, seed, mask: bool):
    """b: how slowly the mean distance over a piece of outline falls with the piece's length L (variance b s^2 / L + const)"""
    rng, Q = np.random.default_rng(seed), []
    for V, link in zip(cams, links):
        for d in V:
            Q += _pieces(dict(d, e=np.asarray(d["r"], float), eok=np.ones(len(d["ds"]), bool)) if mask else d, link, rng)
    Q = np.array(Q) if Q else np.zeros((0, 3))
    P = np.array([(Q[Q[:, 0] == m, 1].mean(), Q[Q[:, 0] == m, 2].mean()) for m in range(len(LENGTHS)) if (Q[:, 0] == m).sum() >= 20])
    if len(P) < 4:
        return 2.5
    A = np.c_[P[:, 1], np.ones(len(P))] / P[:, :1]; z = np.linalg.lstsq(A, np.ones(len(P)), rcond=None)[0]
    if not mask and z[1] <= 0:
        z = np.linalg.lstsq(A[:, :1], np.ones(len(P)), rcond=None)[0]
    return max(1.0, float(z[0]))


def _side_sizes(cams, links, n_j, hand, b_e, b_m, c=3.0, l_min=60.0, n_min=12):
    """tau per channel and camera type.  The plain fit from L's estimate, with the weights L uses (Huber, then Tukey c s: with
    the outliers left in, the externals come out twice too large), leaves the mean distances y of the sides.  The fit absorbs a
    part of a common push, so  E y_i^2 = sum_j K_ij^2 (tau_type(j)^2 + b s^2 / L_j),  K = 1 - U A^-1 U' / S: one equation per
    camera type; a type with fewer than n_min sides (longer than l_min px) takes the size of all sides together"""
    C = len(cams); N = 9 * C + n_j; R = [[_rows(d, n_j) for d in V] for V in cams]; x = np.zeros(N)
    for it in range(9):
        last = it == 8; H, y = np.zeros((N, N)), np.zeros(N); rows = {"m": [], "e": []}
        H[range(9 * C, N), range(9 * C, N)] = 1 / SD_DQ ** 2
        for i in range(C):
            ix = _ix(i, C, N); H[range(9 * i, 9 * i + 9), range(9 * i, 9 * i + 9)] += np.r_[[1e-9] * 6, SHIFT_PRI]
            for d, rr in zip(cams[i], R[i]):
                if last:
                    q0 = sides(torch.as_tensor(np.asarray(d["n"], float)[:, :2]), torch.as_tensor(np.asarray(d["ds"], float)),
                               torch.as_tensor(links[i][np.asarray(d["body"])])).numpy()
                for ch, (J, t, ds, mw) in zip("me", rr):
                    if len(t) < MIN_ROWS:
                        continue
                    u = t - J @ x[ix]; s = _scale(u, ds)
                    w = mw * ds / s ** 2 * (_huber(u) if it < 3 else np.clip(1 - (u / (c * s)) ** 2, 0, None) ** 2)
                    WJ = J * w[:, None]; H[np.ix_(ix, ix)] += WJ.T @ J; y[ix] += WJ.T @ t
                    if last:
                        q = q0 if ch == "m" else q0[np.asarray(d["eok"], bool)]
                        L, S, m = (np.bincount(q, z, minlength=N_UNIT) for z in (ds, w, w * u))
                        U = np.zeros((N_UNIT, 9 + n_j)); np.add.at(U, q, WJ)
                        for l in np.flatnonzero((L > l_min) & (S > 0)):
                            v = np.zeros(N); v[ix] = U[l]
                            rows[ch].append((int(bool(hand[i])), S[l], np.clip(m[l] / S[l], -HUBER, HUBER),
                                             (b_m if ch == "m" else b_e) * s * s / L[l], v))
        if not last:
            x = np.linalg.solve(H, y)
    out, count = {}, {}
    for ch, default in (("m", .2), ("e", .1)):
        r = rows[ch]; ty, S, y, wh = (np.array([z[k] for z in r]) for k in range(4)) if r else (np.zeros(0),) * 4
        count[ch] = [int((ty == p).sum()) for p in (0, 1)]; t2 = np.full(2, default ** 2)
        if len(r) >= n_min:
            U = np.array([z[4] for z in r]); K2 = (np.eye(len(r)) - (U @ np.linalg.solve(H, U.T)) / S[:, None]) ** 2
            t2[:] = max(((y ** 2).sum() - (K2 @ wh).sum()) / K2.sum(), 0.0)
            free = [p for p in (0, 1) if count[ch][p] >= n_min]; rest = [p for p in (0, 1) if p not in free]
            if free:
                a = np.array([[K2[np.ix_(ty == p, ty == q)].sum() for q in (0, 1)] for p in free])
                z = np.array([(y[ty == p] ** 2).sum() - (K2[ty == p] @ wh).sum() for p in free]) - a[:, rest] @ t2[rest]
                t2[free] = np.linalg.solve(a[:, free], z)
        out[ch] = np.sqrt(np.clip(t2, .02 ** 2, None))
    return out, count


def measure(cams, links, n_j, hand):
    """cams[c]: the photos' sample dicts of camera c at the estimate; links[c]: body -> link; hand[c]: a camera on the hand"""
    F, s = _refit(cams, n_j), []
    for V in F:
        def cat(f):
            return np.concatenate([f(d) for d in V] or [np.zeros(0)])
        rm, dm = cat(lambda d: np.asarray(d["r"], float)), cat(lambda d: np.asarray(d["ds"], float))
        re = cat(lambda d: np.asarray(d["e"], float)[np.asarray(d["eok"], bool)])
        de = cat(lambda d: np.asarray(d["ds"], float)[np.asarray(d["eok"], bool)])
        s.append((_scale(rm, dm) if len(rm) > MIN_ROWS else .75, _scale(re, de) if len(re) > MIN_ROWS else .35))
    b_e, b_m = _neighbours(F, links, 0, False), _neighbours(F, links, 1, True)
    tau, count = _side_sizes(cams, links, n_j, hand, b_e, b_m)
    return dict(s=s, b_e=b_e, b_m=b_m, tau_e=tau["e"].tolist(), tau_m=tau["m"].tolist(), n_sides=count["e"],
                P_e=[float(b_e / v ** 2) for v in tau["e"]], P_m=[float(MASK_W * b_m / v ** 2) for v in tau["m"]])
