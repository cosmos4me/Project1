"""A bench of several cameras on one robot with changes to the calibration, made at run time; the package unihec (private, not
in this repository) and the bench are not changed (README.md):
  1 first photo, masks    the box mask and the text mask are both fitted, the one whose fitted model covers its own mask better is kept
  2 first photo, offsets  the shared fit (all cameras, one set of joint offsets) from the first photo on
  3 the fit L             Tukey's weight; one unknown common amount per side of a link's outline (side_fit.py)
  4 the next-view score   the same error model in the information, no constant factor (side_score.py)
The size of a side's error is measured after every fit of all cameras, without the ground truth (outline_error.py).

PYTHONPATH=<unihec> python side_norm/run_bench.py [--unit px|mm] [--without a,b] <bench script> <bench arguments>
  --unit      how the score sums the cameras: px (default; each camera's error as the image shift in its own picture) or mm
              (mm and 0.1 deg; a camera close to the robot then has a small error by geometry and counts for little)
  --without   changes to leave out: masks, offsets, tukey, side (the common amounts in L), score
              side,score: the package's own score with the first-photo offsets and Tukey
With the score, --select-cfg '{"rank_contour": false}' is needed: every candidate is ranked by it."""
import json
import os
import runpy
import sys
import threading

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import unihec.bench.common as B
import unihec.fine.refine as RF
import unihec.fine.stage as FS
import unihec.info.exact_shared as XS
import unihec.pipeline as PL
from unihec.coarse.segment import mask_box
from unihec.info.exact import exact_mesh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import outline_error as OE
import side_fit as SF
import side_score as SS

LOCK, INSIDE = threading.Lock(), threading.local()
CHANGES = {"masks", "offsets", "tukey", "side", "score"}; ON = set(CHANGES)


# ---- the size of the outline's reading error, after every fit of all cameras
def measure(acts):
    if not ON & {"side", "score"}:
        return
    cams, links, hand = [], [], []
    for A in acts:
        f = A.cfg.fine; joints = tuple(int(j) for j in (A.cfg.joints.joints or ()))
        Q = [np.asarray(q, np.float64).copy() for q, _ in A.views]; it = A.intr
        if getattr(A, "dq", None) is not None and joints:
            for q in Q:
                q[list(joints)] += np.asarray(A.dq, np.float64)
        mesh = exact_mesh(A.fit_model, f.exact_simplify, fit=True)
        K = (float(it.fx), float(it.fy), float(it.cx), float(it.cy), int(it.width), int(it.height))
        with torch.no_grad():
            V = RF.ContourViews(mesh, K, Q, [im for _, im in A.views], A.masks, A.mask_ok, f.min_px, f.edge_window, f.edge_step, pix_off=f.pix_off)
            V.joints = joints
            D = V.evaluate(np.asarray(A.w2c, np.float64), np.zeros(len(joints)) if joints else None)
        cams.append([{k: d[k].detach().cpu().numpy() for k in ("r", "e", "eok", "ds", "h", "uv", "G", "n", "body")} for d in D])
        links.append(OE.links_of(mesh.moved.cpu().numpy())); hand.append(getattr(mesh, "hand", None) is not None)
    m = OE.measure(cams, links, len(joints), hand)
    with LOCK:
        SS.STATS.clear(); SS.STATS.update(m)
        SF.STATE.update(P=dict(m=m["P_m"], e=m["P_e"]) if "side" in ON else None, link=torch.as_tensor(links[0], device="cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[side-norm] {len(acts[0].views)} photo(s): a side's error {m['tau_e'][0]:.3f} px (external), {m['tau_e'][1]:.3f} px (on the hand), "
          f"{m['n_sides']} sides, neighbours x{m['b_e']:.1f}", flush=True)


_fit_shared, _each_camera = PL.fit_shared, PL.each_camera


def _shared(acts, final, parallel):
    """the package's shared fit; its inner each_camera calls are not the bench's"""
    INSIDE.on = True
    try:
        return _fit_shared(acts, final, parallel)
    finally:
        INSIDE.on = False


def fit_shared(acts, final=True, parallel=True):
    r = _shared(acts, final, parallel)
    if len(acts) > 1:
        measure(acts)
    return r


def each_camera(items, fn):
    """the first photo: after the cameras' own fits (offsets held at 0) the shared fit, once without the common amounts, whose
    residuals tell their size, and once with them"""
    n0 = [len(getattr(a, "history", None) or []) for a in items]; r = _each_camera(items, fn)
    fitted = all(len(getattr(a, "history", None) or []) > n for a, n in zip(items, n0))
    if not getattr(INSIDE, "on", False) and fitted and len(items) > 1 and all(len(a.views) == 1 for a in items):
        if "offsets" in ON:
            SF.STATE.update(P=None); _shared(items, False, True)
            if "side" in ON:
                measure(items); _shared(items, False, True)
        measure(items)
    return r


# ---- the first photo's two masks: fit both, keep the one its fitted model covers better
_segment0, _fit_coarse0 = PL.ActiveCalibration._segment, PL.ActiveCalibration._fit_coarse


def _iou(a, b):
    return float((a & b).sum()) / max(1.0, float((a | b).sum()))


def _segment(self, q, rgb_u8, w2c, sil):
    c = self.cfg.coarse
    if not (self.w2c is None and c.use_init and c.first_view == "both"):
        return _segment0(self, q, rgb_u8, w2c, sil)
    text = np.asarray(self.segmenter.ground(rgb_u8, c.ground_text, c.ground_union), bool)
    box = np.asarray(self.segmenter(rgb_u8, mask_box(sil, c.mask_margin if c.first_mask_margin is None else c.first_mask_margin)), bool)
    self._two = dict(box=box, text=text)
    return text if _iou(text, sil) > _iou(box, sil) else box


def _fit_coarse(self, final):
    two = getattr(self, "_two", None)
    if self.w2c is not None or not two or len(self.views) != 1:
        return _fit_coarse0(self, final)
    self._two = None; got = {}; q = self._qd(self.views[0][0])
    for k, m in two.items():
        if not m.any():
            continue
        self.masks[0], self.mask_ok[0] = m, True
        p = self._fit_prepare(final); r = self.fit_model.silhouette_fit(p["views"], p["start"], p["intr"], p["cc"])
        with torch.no_grad():
            a = self.fit_model.render(q, np.asarray(r.w2c, np.float64), self.intr)[1][0].cpu().numpy() > 0.5
        got[k] = (_iou(a, m), p, r)
    if not got:
        return _fit_coarse0(self, final)
    k = max(got, key=lambda x: got[x][0]); p, self.result = got[k][1], got[k][2]
    self.masks[0], self.mask_candidates[0] = two[k], two[k][None]
    print("[side-norm] first mask: " + ", ".join(f"{n} covers {v[0]:.3f}" for n, v in got.items()) + f" -> {k}", flush=True)
    r = self._fit_finish(p)
    if self.cfg.uncertainty.consistency:
        self._update_consistency()
    return r


# ---- the benchmark's starts: exactly rot_deg / trans_mm off the truth in a random direction
WEB = os.environ.get("UNIHEC_WEB_STARTS", "")      # optional: a folder with recorded starts for scenes 1 and 4, else drawn
STARTS = [(np.asarray(c["truth_w2c"], float), np.asarray(c["initial_w2c"], float)) for s in (1, 4) if WEB
          for c in json.load(open(f"{WEB}/scene{s}-seed1-5deg/replay.json"))["cameras"]]


def exact_start(T, rot_deg, trans_mm, rng):
    T = np.asarray(T, float); ax, d = rng.standard_normal(3), rng.standard_normal(3); N = np.eye(4)
    N[:3, :3] = Rotation.from_rotvec(np.radians(rot_deg) * ax / np.linalg.norm(ax)).as_matrix() @ T[:3, :3]
    c = -T[:3, :3].T @ T[:3, 3] + trans_mm / 1e3 * d / np.linalg.norm(d); N[:3, 3] = -N[:3, :3] @ c
    if (rot_deg, trans_mm) == (5, 50):
        for truth, start in STARTS:
            if np.abs(T - truth).max() < 1e-3:
                N = start.copy()
    return N


def install(unit: str = "px", without=()):
    ON.clear(); ON.update(CHANGES - set(without)); SS.UNIT = unit
    if ON & {"tukey", "side"}:
        SF.install(RF, FS, 3.0 if "tukey" in ON else None)
    PL.fit_shared, PL.each_camera = fit_shared, each_camera
    if "masks" in ON:
        PL.ActiveCalibration._segment, PL.ActiveCalibration._fit_coarse = _segment, _fit_coarse
    if "score" in ON:
        XS.ExactSilhouetteShared = SS.SideScore
    B.perturb_se3 = exact_start


if __name__ == "__main__":
    argv, unit, without = sys.argv[1:], "px", set()
    while argv[:1] in (["--unit"], ["--without"]):
        if argv[0] == "--unit":
            unit = argv[1]
        else:
            without = set(argv[1].split(","))
        argv = argv[2:]
    if unit not in ("mm", "px") or without - CHANGES or not argv:
        sys.exit(__doc__)
    install(unit, without); print(f"[side-norm] unit {unit}, changes {sorted(ON)}", flush=True)
    sys.argv = argv; runpy.run_path(argv[0], run_name="__main__")
