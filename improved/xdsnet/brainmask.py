"""Approximate atlas-free brain mask (3-D morphology over one scan's 61 slices).
NOT a validated brain extractor; used only for the skull-stripping sensitivity analysis."""
import cv2
import numpy as np
from scipy import ndimage as ndi


def brain_mask(vol):
    vol = vol.astype(np.float32)
    nz = vol[vol > 5].astype(np.uint8).reshape(-1, 1)
    t = cv2.threshold(nz, 0, 255, cv2.THRESH_OTSU)[0]
    Z, H, W = vol.shape
    head = vol > .3 * t
    ys, xs = np.where(head.any(0))
    cy, cx = int(np.median(ys)), int(np.median(xs))
    core = vol[Z // 2:, cy - 35:cy + 35, cx - 45:cx + 45]
    core = core[core > .6 * t]
    wm = np.median(core) if core.size else t
    fg = (vol > .55 * wm) & (vol < 1.45 * wm)          # drop CSF/bone (dark) and fat/scalp (bright)
    st = ndi.generate_binary_structure(3, 1)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)).astype(bool)[None]
    er = ndi.binary_erosion(fg, st) & ndi.binary_erosion(fg, disk)
    lab, n = ndi.label(er, st)
    if n == 0:
        return np.zeros_like(fg)
    m = lab == 1 + int(np.argmax(ndi.sum_labels(er, lab, range(1, n + 1))))
    m = ndi.binary_dilation(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)).astype(bool)[None]) & fg
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    out = []
    for s in m:                                         # close sulci and ventricles in-plane
        s = cv2.morphologyEx(np.pad(s.astype(np.uint8), 12), cv2.MORPH_CLOSE, k)[12:-12, 12:-12]
        out.append(ndi.binary_fill_holes(s))
    return np.stack(out)
