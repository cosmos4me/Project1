"""The shared fit L of all cameras and the joint offsets with Tukey's weight and one unknown common amount per side of a link:

    L = sum_samples ds / s^2 rho(t - u_side) + sum_sides P / 2 u_side^2,      P = b / tau^2   (outline_error.measure)

The u are solved in closed form inside the normal equations (marginalised), all photos and channels in one batch.  The fit runs once with Huber as it is and once more
from its solution with rho = Tukey's biweight at c s: a sample farther than c x its photo's own scale pulls nothing.
install() replaces functions of unihec.fine.refine at run time; the package is not changed."""
import threading

import torch

from outline_error import N_UNIT, sides

STATE = dict(P=None, link=None)                    # P: {"m": [external, hand], "e": [...]} or None (no common amounts yet)
_TL = threading.local()


def _tukey():
    return getattr(_TL, "tukey", False)


def _common():
    return getattr(_TL, "on", False) and STATE["P"] is not None


def _side(d):
    link = STATE["link"].to(d["ds"].device)[d["body"].long()]
    return sides(d["n"][:, :2].to(d["ds"].dtype), d["ds"], link)


def install(RF, FS=None, c=3.0):
    """RF: unihec.fine.refine; FS: unihec.fine.stage (it imports fine_fit_multi by name); c None: Huber alone, as the package"""
    objective0, normal0, fit0, evaluate0 = RF.objective, RF._normal_eq_ext, RF.fine_fit_multi, RF.ContourViews.evaluate
    dt = torch.float64

    def weight(t, s, huber_c):
        if _tukey():
            return torch.clamp(1 - (t / (c * s)) ** 2, min=0.0) ** 2
        return torch.clamp(huber_c / t.abs().clamp_min(1e-9), max=1.0)

    def rho(t, s, huber_c):
        if _tukey():
            k = (c * s) ** 2 / 6
            return k * (1 - torch.clamp(1 - (t / (c * s)) ** 2, min=0.0) ** 3)
        return RF.huber(t, huber_c)

    def amounts(t, w0, s, g, P, huber_c):
        """the sides' common amounts, all photos and channels at once (g: photo-channel x side, P: each unit's penalty): a few
        reweighted means, first with Huber's weights"""
        u = torch.zeros_like(P)
        for _ in range(6):
            w = w0 * torch.clamp(huber_c / (t - u[g]).abs().clamp_min(1e-9), max=1.0)
            u = torch.zeros_like(P).index_add_(0, g, w * t) / (torch.zeros_like(P).index_add_(0, g, w) + P)
        if _tukey():
            for _ in range(8):
                w = w0 * weight(t - u[g], s, huber_c)
                u = torch.zeros_like(P).index_add_(0, g, w * t) / (torch.zeros_like(P).index_add_(0, g, w) + P)
        return u

    def channels(d, s_m, s_e, delta, kappa, delta_e, cfg):
        """(channel, distance, weight before the loss, scale, rows)"""
        if cfg.mask_w > 0:
            yield "m", RF._mask_res(d, delta, kappa), cfg.mask_w * d["ds"] / s_m ** 2, s_m, slice(None)
        if RF._has_edge(d, cfg):
            k = d["eok"]
            yield "e", RF._edge_res(d, delta_e), d["ds"][k] / s_e ** 2, s_e, k

    def penalty(d, ch):
        return STATE["P"][ch][int(bool(d["hand"]))]

    def gather(D, delta, kappa, delta_e, sm, se, cfg, nj=None):
        """every photo's channels at once: distances t, weights before the loss w0, scales s (per sample); with the common
        amounts the unit of each sample g (photo-channel x side) and each unit's penalty P; with nj the rows J"""
        T, W0, S, G, P, J = [], [], [], [], [], []
        common = _common(); N = RF.N_PARAM
        for d, s_m, s_e in zip(D, sm, se):
            q = _side(d) if common else None
            for ch, t, w0, s, k in channels(d, s_m, s_e, delta, kappa, delta_e, cfg):
                T.append(t); W0.append(w0); S.append(torch.ones_like(t) * s)
                if common:
                    G.append(q[k] + N_UNIT * len(P)); P.append(penalty(d, ch))
                if nj is not None:
                    Gd = d["G"][k]; Jp = torch.zeros(len(t), N + nj, dtype=dt, device=t.device); Jp[:, :6] = Gd[:, :6]; Jp[:, N:] = Gd[:, 6:6 + nj]
                    if ch == "m":
                        Jp[:, RF.I_DELTA] = 1.0
                        if cfg.kappa:
                            Jp[:, RF.I_KAPPA] = d["h"]
                    else:
                        Jp[:, RF.I_EDGE] = 1.0
                    J.append(Jp)
        if not T:
            return None
        t = torch.cat(T)
        g = torch.cat(G) if common else None
        Pu = torch.as_tensor(P, dtype=t.dtype, device=t.device).repeat_interleave(N_UNIT) if common else None
        return t, torch.cat(W0), torch.cat(S), g, Pu, (torch.cat(J) if nj is not None else None)

    def objective(D, delta, kappa, delta_e, sm, se, cfg):
        if not (_tukey() or _common()):
            return objective0(D, delta, kappa, delta_e, sm, se, cfg)
        X = gather(D, delta, kappa, delta_e, sm, se, cfg); L = 0.0
        if X is not None:
            t, w0, s, g, P, _ = X; Lt = 0.0
            if g is not None:
                u = amounts(t, w0, s, g, P, cfg.huber_c); t = t - u[g]; Lt = .5 * (P * u * u).sum()
            L = float(Lt + (w0 * rho(t, s, cfg.huber_c)).sum())
        return (L + 0.5 * (delta / cfg.sd_delta) ** 2 + 0.5 * kappa ** 2 / cfg.sd_kappa ** 2 + RF._edge_prior(delta_e, cfg))

    def normal_equations(D, delta, kappa, delta_e, sm, se, cfg, nj, with_priors=True):
        if not (_tukey() or _common()):
            return normal0(D, delta, kappa, delta_e, sm, se, cfg, nj, with_priors)
        if isinstance(delta_e, (tuple, list)):
            raise NotImplementedError("FineConfig.edge_shift")
        N = RF.N_PARAM; dev = D[0]["ds"].device
        H = torch.zeros(N + nj, N + nj, dtype=dt, device=dev); b = torch.zeros(N + nj, dtype=dt, device=dev)
        X = gather(D, delta, kappa, delta_e, sm, se, cfg, nj)
        if X is not None:
            t, w0, s, g, P, J = X
            if g is not None:
                u = amounts(t, w0, s, g, P, cfg.huber_c)
                w = w0 * weight(t - u[g], s, cfg.huber_c); WJ = J * w[:, None]
                U = torch.zeros(len(P), N + nj, dtype=dt, device=dev).index_add_(0, g, WJ)
                S = torch.zeros(len(P), dtype=dt, device=dev).index_add_(0, g, w) + P
                m = torch.zeros(len(P), dtype=dt, device=dev).index_add_(0, g, w * t)
                H += WJ.T @ J - (U / S[:, None]).T @ U; b += WJ.T @ t - U.T @ (m / S)
            else:
                w = w0 * weight(t, s, cfg.huber_c); WJ = J * w[:, None]; H += WJ.T @ J; b += WJ.T @ t
        if with_priors:
            for i, v, sd in ((RF.I_DELTA, delta, cfg.sd_delta), (RF.I_KAPPA, kappa, cfg.sd_kappa), (RF.I_EDGE, delta_e, cfg.sd_delta_edge)):
                H[i, i] += 1.0 / sd ** 2; b[i] -= v / sd ** 2
        H[:6, :6] += 1e-9 * torch.eye(6, dtype=dt, device=dev)
        return H, b

    def fine_fit_multi(problems, cfg=None, joints=(), dq0=None, sd_dq=None, fix_dq=False):
        kw = {} if sd_dq is None else dict(sd_dq=sd_dq); cfg = cfg if cfg is not None else RF.FineConfig()
        old = (getattr(_TL, "on", False), getattr(_TL, "tukey", False)); _TL.on, _TL.tukey = True, False
        try:
            r, dq, info = fit0(problems, cfg, joints, dq0, fix_dq=fix_dq, **kw)
            # the second pass only from a sound first one, in the narrow (3 px) edge window
            if c is None or float(cfg.edge_window) > 3.0 + 1e-6 or not all(x.ok and not x.info.get("no_data") and x.info.get("n_px") for x in r):
                return r, dq, info
            _TL.tukey = True
            r2, dq2, info2 = fit0([(v, x.w2c) for (v, _), x in zip(problems, r)], cfg, joints, dq, fix_dq=fix_dq, **kw)
            if not all(x.ok for x in r2):
                return r, dq, info
            for x, y in zip(r2, r):
                x.info["iters_huber"] = y.info.get("iters")
            return r2, dq2, info2
        finally:
            _TL.on, _TL.tukey = old

    def evaluate(self, *a, **k):
        """every photo's samples say whether their camera sits on the hand"""
        out = evaluate0(self, *a, **k); hand = getattr(self.mesh, "hand", None) is not None
        for d in out:
            d["hand"] = hand
        return out

    RF.objective, RF._normal_eq_ext, RF.fine_fit_multi, RF.ContourViews.evaluate = objective, normal_equations, fine_fit_multi, evaluate
    if FS is not None:
        FS.fine_fit_multi = fine_fit_multi
