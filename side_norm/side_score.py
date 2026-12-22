"""The next-view score with the fit's own error model (side_fit.py, outline_error.py), with the interface the selector reads:

    I = sum over photos, sides [ sum w g g^T - U U^T / (S + b / tau^2) ] / b,    w = ds / s^2,  U = sum w g,  S = sum w
    R = sum over cameras tr(W_c [I^-1]_c)          all cameras and the shared joint offsets in one matrix

for both channels of L (mask outline with its weight, colour edge), with L's per-camera constants (delta, kappa, delta_E)
marginalised.  A side however long counts as one reading of its position (error tau); how the samples of a side move
differently, and that a camera close by sees 1 mm as more pixels (g), keep their information.
unit "px" (default): the mean squared image shift of the workspace box in each camera's own picture; "mm": W in mm^2 + (0.1 deg)^2."""
import math

import numpy as np
import torch

import unihec.info.exact_shared as XS
from unihec.info.contour import W_RISK
from unihec.model import exact_silhouette as XG

from outline_error import MASK_W, MIN_ROWS, N_UNIT, QUARTER, links_of, sides

UNIT, STATS = "px", {}                             # set by run_bench.py: the unit; outline_error.measure's latest result
HUBER_MEAN = {False: (0.9806, 0.9180), True: (0.9830, 0.9872)}      # mean Huber factor of (mask, edge), external | on the hand
SHIFT_PRI = (1.0, 1.0 / 0.5 ** 2, 1.0)             # 1 / sd^2 of delta, kappa, delta_E (FineConfig)
POSE_PRI = (1 / 0.2 ** 2,) * 3 + (1 / math.radians(20.0) ** 2,) * 3
SD_DQ = math.radians(0.3)
BOX = np.random.default_rng(0).uniform([0.3, -0.3, 0.0], [0.7, 0.3, 0.5], (2000, 3))       # the workspace, robot base frame (m)


def information(G, ds, h, g, s, huber_mean, P_m, P_e, b):
    """one photo's information [9 + nJ, 9 + nJ] over (pose 6, delta, kappa, delta_E, offsets), the sides' amounts marginalised"""
    n, nj = G.shape[0], G.shape[1] - 6; d = 9 + nj; kw = dict(dtype=G.dtype, device=G.device)
    J = torch.zeros(n, d, **kw); J[:, :6] = G[:, :6]; J[:, 9:] = G[:, 6:]
    Jm = J.clone(); Jm[:, 6] = 1.0; Jm[:, 7] = h
    Je = J; Je[:, 8] = 1.0; I = 0
    for JJ, w, P in ((Jm, MASK_W * huber_mean[0] * ds / s[0] ** 2, P_m), (Je, huber_mean[1] * ds / s[1] ** 2, P_e)):
        WJ = JJ * w[:, None]; U = torch.zeros(N_UNIT, d, **kw).index_add_(0, g, WJ); S = torch.zeros(N_UNIT, **kw).index_add_(0, g, w)
        I = I + WJ.T @ JJ - (U / (S + P)[:, None]).T @ U
    return I / b


def sides_batch(n, ds, link, img, n_img):
    """outline_error.sides for the samples of many photos at once (img: each sample's photo) -> photo x side unit"""
    gl = img * (N_UNIT // 4) + link

    def z(v):
        return torch.zeros(n_img * (N_UNIT // 4), dtype=ds.dtype, device=ds.device).index_add_(0, gl, v)
    th = 0.5 * torch.atan2(2 * z(ds * n[:, 0] * n[:, 1]), z(ds * (n[:, 0] ** 2 - n[:, 1] ** 2)))[gl]
    a = torch.atan2(-torch.sin(th) * n[:, 0] + torch.cos(th) * n[:, 1], torch.cos(th) * n[:, 0] + torch.sin(th) * n[:, 1])
    return 4 * gl + torch.remainder(torch.round(a / QUARTER), 4).long()


def information_batch(G, ds, h, g, img, n_img, s, huber_mean, P_m, P_e, b):
    """information() of many photos at once (img: each sample's photo, g: photo x side unit) -> [n_img, 9 + nJ, 9 + nJ]"""
    n, nj = G.shape[0], G.shape[1] - 6; d = 9 + nj; kw = dict(dtype=G.dtype, device=G.device)
    I = torch.zeros(n_img, d, d, **kw)
    if n == 0:
        return I
    J = torch.zeros(n, d, **kw); J[:, :6] = G[:, :6]; J[:, 9:] = G[:, 6:]
    Jm = J.clone(); Jm[:, 6] = 1.0; Jm[:, 7] = h
    Je = J; Je[:, 8] = 1.0
    o = torch.argsort(img, stable=True); io = img[o]; cnt = torch.bincount(img, minlength=n_img)
    pos = torch.arange(n, device=G.device) - (torch.cumsum(cnt, 0) - cnt)[io]; m = int(cnt.max())
    for JJ, w, P in ((Jm, MASK_W * huber_mean[0] * ds / s[0] ** 2, P_m), (Je, huber_mean[1] * ds / s[1] ** 2, P_e)):
        WJ = JJ * w[:, None]
        A = torch.zeros(n_img, m, d, **kw); A[io, pos] = WJ[o]
        B = torch.zeros(n_img, m, d, **kw); B[io, pos] = JJ[o]
        U = torch.zeros(n_img * N_UNIT, d, **kw).index_add_(0, g, WJ).view(n_img, N_UNIT, d)
        S = (torch.zeros(n_img * N_UNIT, **kw).index_add_(0, g, w) + P).view(n_img, N_UNIT)
        I = I + A.transpose(1, 2) @ B - torch.einsum("nud,nu,nue->nde", U, 1 / S, U)
    return I / b


def pose_covariances(I, jidx, n_j):
    """I: per camera [B, 9 + nJ_c, 9 + nJ_c]; jidx: per camera its joints among the shared ones -> per camera [B, 6, 6]"""
    C = len(I); jg = 9 * C; D = jg + n_j; B = I[0].shape[0]; kw = dict(dtype=I[0].dtype, device=I[0].device)
    M = torch.zeros(D, D, **kw)
    for c in range(C):
        M[range(9 * c, 9 * c + 9), range(9 * c, 9 * c + 9)] = torch.tensor(POSE_PRI + SHIFT_PRI, **kw)
    M[range(jg, D), range(jg, D)] = 1 / SD_DQ ** 2
    M = M[None].expand(B, D, D).clone()
    for c in range(C):
        ix = torch.tensor(list(range(9 * c, 9 * c + 9)) + [jg + j for j in jidx[c]], device=kw["device"])
        M[:, ix[:, None], ix[None, :]] += I[c]
    Ci = torch.linalg.inv(M)
    return [Ci[:, 9 * c:9 * c + 6, 9 * c:9 * c + 6] for c in range(C)]


def pixel_weight(K, w2c, boxes):
    """W with xi' W xi = the mean squared image shift (px^2) of the workspace points in view (xi: a small motion in the camera frame)"""
    fx, fy, cx, cy, Wd, Hd = K; R, t = np.asarray(w2c)[:3, :3], np.asarray(w2c)[:3, 3]; acc = np.zeros((6, 6)); n = 0
    for P in boxes:
        X = P @ R.T + t; z = X[:, 2]; ok = z > 1e-3
        u, v = fx * X[:, 0] / np.where(ok, z, 1) + cx, fy * X[:, 1] / np.where(ok, z, 1) + cy
        ok &= (u >= 0) & (u < Wd) & (v >= 0) & (v < Hd); X = X[ok]
        if not len(X):
            continue
        x, y, zz = X[:, 0], X[:, 1], X[:, 2]
        Pj = np.zeros((len(X), 2, 3)); Pj[:, 0, 0] = fx / zz; Pj[:, 0, 2] = -fx * x / zz ** 2
        Pj[:, 1, 1] = fy / zz; Pj[:, 1, 2] = -fy * y / zz ** 2
        A = np.zeros((len(X), 3, 6)); A[:, :, :3] = np.eye(3)
        A[:, 0, 4], A[:, 0, 5], A[:, 1, 3], A[:, 1, 5], A[:, 2, 3], A[:, 2, 4] = zz, -y, -zz, x, y, -x
        J = Pj @ A; acc += np.einsum("pki,pkj->ij", J, J); n += len(X)
    return acc / max(n, 1)


def hand_pose(cal, q):
    with torch.no_grad():
        cal.deformed_gaussians(np.asarray(q, np.float64))
        return cal.hand_pose(np.asarray(q, np.float64)).detach().double().cpu().numpy()


class SideScore:
    """posts: the cameras' Posteriors; cals, intrs: each camera's model and intrinsics; qs: per camera its acquired
    configurations (its offsets applied)"""

    def __init__(self, posts, cals, intrs, qs, simplify: float = 0.2, min_fraction=None):
        if not STATS:
            raise RuntimeError("no outline error measured yet (run_bench.py measures it after every fit of all cameras)")
        self.posts, self.C, self.stats = posts, len(posts), dict(STATS)
        self.meshes = [XS.exact_mesh(c, simplify, min_fraction) for c in cals]
        self.K = [(float(i.fx), float(i.fy), float(i.cx), float(i.cy), int(i.width), int(i.height)) for i in intrs]
        self.js = [tuple(int(j) for j in tuple(p.model.cfg.joints)[:p.nJ]) for p in posts]
        self.hand = [getattr(m, "hand", None) is not None for m in self.meshes]
        self.links = [torch.as_tensor(links_of(m.moved.cpu().numpy()), device=XG.DEV) for m in self.meshes]
        self.hyps = [[h for h in p.hypotheses.detach().double().cpu().numpy()] for p in posts]
        self.nS = min(len(h) for h in self.hyps)
        self.memo = {}                                 # (number of hypotheses, candidate) -> R, for this decision
        shared = []
        for J in self.js:
            shared += [j for j in J if j not in shared]
        self.jidx, self.n_j = [[shared.index(j) for j in J] for J in self.js], len(shared)
        self.acquired = []
        for c, (p, m, K, J) in enumerate(zip(posts, self.meshes, self.K, self.js)):
            body_only = self.hand[c] and bool(getattr(p.model.cfg, "exclude_hand", False))
            Q = [np.asarray(q, np.float64) for q in qs[c]]; moving = [j > 0 or body_only for j in range(len(Q))]
            S = XG.contour_samples(m, Q, np.asarray(p.w2c_hat, np.float64), K, J, moving_only=moving if len(set(moving)) > 1 else moving[0])
            I = torch.zeros(9 + len(J), 9 + len(J), dtype=XG.DT, device=XG.DEV)
            for q, s in zip(Q, S):
                I = I + float(p.weight(q)) * self._photo(c, s)
            self.acquired.append(I)
        self.W = []
        for c, (p, cal, K) in enumerate(zip(posts, cals, self.K)):
            if UNIT == "mm":
                W = np.asarray(W_RISK, np.float64)
            elif self.hand[c]:                         # the workspace seen from the hand at the acquired configurations
                W = pixel_weight(K, p.w2c_hat, [(BOX - T[:3, 3]) @ T[:3, :3] for T in (hand_pose(cal, q) for q in qs[c])])
            else:
                W = pixel_weight(K, p.w2c_hat, [BOX])
            self.W.append(torch.as_tensor(W, dtype=XG.DT, device=XG.DEV))

    def _photo(self, c, s):
        """the information of one photo's contour samples (those in the image)"""
        K, st, d = self.K[c], self.stats, 9 + len(self.js[c]); zero = torch.zeros(d, d, dtype=XG.DT, device=XG.DEV)
        if len(s["ds"]) == 0:
            return zero
        uv = s["uv"] - 0.5                             # FineConfig.pix_off, as the fit's samples
        ok = (uv[:, 0] >= 0) & (uv[:, 0] <= K[4] - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= K[5] - 1)
        if int(ok.sum()) < MIN_ROWS:
            return zero
        ds, hand = s["ds"][ok].to(XG.DT), int(self.hand[c])
        g = sides(s["n"][ok][:, :2].to(XG.DT), ds, self.links[c][s["body"][ok].long()])
        return information(s["G"][ok].to(XG.DT), ds, s["h"][ok].to(XG.DT), g, st["s"][c], HUBER_MEAN[self.hand[c]],
                           st["P_m"][hand], st["P_e"][hand], st["b_e"])

    def risk_many(self, cands, chunk: int = 8):
        """cands: per camera the candidates' configurations (its offsets applied) -> R of each"""
        n = len(cands[0])
        keys = [(self.nS,) + tuple(np.asarray(cands[c][i], np.float64).tobytes() for c in range(len(cands))) for i in range(n)]
        miss = [i for i, k in enumerate(keys) if k not in self.memo]
        if miss:
            vals = self._risk_many([[cands[c][i] for i in miss] for c in range(len(cands))], chunk)
            self.memo.update({keys[i]: float(v) for i, v in zip(miss, vals)})
        return np.array([self.memo[k] for k in keys], np.float64)

    def _candidates(self, c, Q, hyps):
        """every candidate (Q) at every hypothesis (hyps) of camera c -> [len(Q), len(hyps), d, d]: _photo of each pair, their
        contour samples from one batched call"""
        m, K, J, st, hand = self.meshes[c], self.K[c], self.js[c], self.stats, int(self.hand[c])
        B, S = len(Q), len(hyps); NI, d = B * S, 9 + len(J); cap = []
        V, A, C = XG.pose_batch(m, Q)
        XG.exact_info_batch(m, V, A, C, hyps, K, J, True, 1.0, capture=cap)
        if not cap:
            return torch.zeros(B, S, d, d, dtype=XG.DT, device=XG.DEV)
        smp = {k: torch.cat([p[k] for p in cap]) for k in ("img", "uv", "n", "G", "ds", "h", "body")}
        uv = smp["uv"] - 0.5                           # FineConfig.pix_off, as the fit's samples
        ok = (uv[:, 0] >= 0) & (uv[:, 0] <= K[4] - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= K[5] - 1)
        img = smp["img"][ok].long(); keep = (torch.bincount(img, minlength=NI) >= MIN_ROWS)[img]; img = img[keep]

        def sel(x):
            return x[ok][keep]
        ds = sel(smp["ds"]).to(XG.DT)
        g = sides_batch(sel(smp["n"])[:, :2].to(XG.DT), ds, self.links[c][sel(smp["body"]).long()], img, NI)
        I = information_batch(sel(smp["G"]).to(XG.DT), ds, sel(smp["h"]).to(XG.DT), g, img, NI, st["s"][c], HUBER_MEAN[self.hand[c]],
                              st["P_m"][hand], st["P_e"][hand], st["b_e"])
        return I.view(B, S, d, d)

    def _risk_many(self, cands, chunk):
        n, out, i = len(cands[0]), [], 0
        hw = self.posts[0]._hyp_weights(self.nS).to(XG.DT)
        with torch.no_grad():
            while i < n:
                b = min(chunk, n - i)
                try:
                    I = []
                    for c, p in enumerate(self.posts):
                        Q = [np.asarray(q, np.float64) for q in cands[c][i:i + b]]
                        w = torch.as_tensor([float(p.weight(q)) for q in Q], dtype=XG.DT, device=XG.DEV)
                        H = self._candidates(c, Q, [np.asarray(x, np.float64) for x in self.hyps[c][:self.nS]])
                        I.append((self.acquired[c][None, None] + w[:, None, None, None] * H).reshape(b * self.nS, *H.shape[2:]))
                    cov = pose_covariances(I, self.jidx, self.n_j)
                    R = sum(torch.einsum("ij,bji->b", self.W[c], cov[c]) for c in range(self.C)).view(b, self.nS)
                    out.append((R * hw[None].to(R.device)).sum(1).cpu().numpy()); i += b
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if chunk == 1:
                        raise
                    chunk //= 2
        return np.concatenate(out)
