#!/usr/bin/env python3
"""
Build a training set by injecting simulated arcs into real COSMOS-Web cutouts.

Motivation
----------
The existing simulated set (custom_20251205_*) is rendered analytically end to end:
every pixel is synthetic, the generator config sets psf_type="NONE" so the arcs are
mathematically sharp, and "real fields" means real Sersic *parameters* re-rendered,
not real pixels. Measured against real cutouts the two domains differ by ~10x in
background level, 5-7x in background noise and 4-8x in high-frequency power, and the
detector trained on them swings between calling every real cutout a lens and calling
none of them one.

This script takes the opposite approach: the background, the noise, the PSF and the
neighbouring sources are all real because the base image *is* a real cutout. Only the
arc is simulated, and it is PSF-convolved before being added.

Pairing
-------
Each selected base cutout yields BOTH a positive and a negative:

    positive = base + psf_convolved_arc
    negative = base                       (untouched)

so the two classes are identical in every respect except the arc. Nothing in the
background, noise, or neighbour distribution can be used as a shortcut. A base that is
itself an undiscovered lens contaminates the negative class, but the lens rate among
the 43k candidates is ~1e-3, which is negligible here.

Domain
------
The 43k search cutouts are NOT raw flux: they have already been percentile-normalized
to [0, 1] and floored at zero, so ~32% of every image is exactly 0 after the detector's
own normalization pass. The simulated set and the COWLS validation lenses are raw flux
(0.5-0.8% at zero, ~40% of pixels negative). That difference alone separates the two
domains, which is why a detector scoring 0.97 on COWLS returns round clumps on the 43k.
Building the training set out of the search cutouts themselves removes this by
construction: base, background, noise floor and clipping are whatever the search set is.

The consequence is that the injected arc is scaled relative to the base's own central
flux in those same clipped units. That is self-consistent for appearance but is not a
photometric calibration, so manifest flux_ratio is a contrast, not a magnitude.

Status
------
LenstronomyArcRenderer is active: SIE + external shear deflector, Sersic source, lens
equation solved by ray shooting on a supersampled grid. AnalyticArcRenderer is retained
behind --renderer analytic as the hand-drawn reference.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from jwst_sim_supervised_lens_detector_v3 import (
    is_valid_data_file,
    load_npy_hwc,
    read_elliptical_ids,
    file_matches_elliptical_ids,
)

BANDS = ["F115W", "F150W", "F277W", "F444W"]

# Directory name the detector expects for segmentation supervision; pair it with
# --mask-kind intermediate_lens_only when training. The arc IS the lensed source here,
# with the deflector's light left in the base image, so "lens_only" is the right slot.
MASK_KIND = "intermediate_lens_only"

# NIRCam PSF FWHM in arcsec, used only by the Gaussian fallback when the PSFEx
# tiles cannot be read (reading them needs astropy, which is not installed yet).
NIRCAM_FWHM_ARCSEC = {"F115W": 0.040, "F150W": 0.050, "F277W": 0.092, "F444W": 0.145}

try:  # astropy is optional until the real PSF tiles are wired in
    from astropy.io import fits  # type: ignore
    ASTROPY_AVAILABLE = True
except Exception:  # pragma: no cover
    fits = None
    ASTROPY_AVAILABLE = False


# =========================================================
# PSF
# =========================================================

def gaussian_psf(fwhm_arcsec: float, pixel_scale: float, size: int = 41) -> np.ndarray:
    """Normalized Gaussian PSF kernel, used when a measured PSF is unavailable."""
    sigma_pix = (fwhm_arcsec / pixel_scale) / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    if size % 2 == 0:
        size += 1
    half = size // 2
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    k = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma_pix ** 2))
    total = float(k.sum())
    return (k / total).astype(np.float32) if total > 0 else k.astype(np.float32)


class PSFProvider:
    """
    Serves one PSF kernel per band.

    The psf_v5_30mas tree has per-lens directories, but on this filesystem all 1740
    of those entries are broken symlinks into /n23data2. The per-tile files under
    tiles/ are real, so tiles are the usable unit. PSF varies by tile, and drawing a
    tile at random is itself a reasonable way to model that variation.

    Within a tile the *_kernel.fits files are not group-readable by this account, so
    the PSFEx *.psf files are read instead; see _load_psfex.
    """

    def __init__(self, tiles_root: Optional[Path], pixel_scale: float, seed: int = 0,
                 kernel_half: int = 30):
        self.tiles_root = Path(tiles_root) if tiles_root else None
        self.pixel_scale = float(pixel_scale)
        self.kernel_half = int(kernel_half)
        self.rng = random.Random(seed)
        self.tiles: List[Path] = []
        self._cache: Dict[Tuple[str, str], np.ndarray] = {}
        self.used_fallback = False
        self.sources: Dict[str, int] = {}

        if self.tiles_root and self.tiles_root.exists():
            self.tiles = sorted([p for p in self.tiles_root.iterdir() if p.is_dir()])

    def _load_psfex(self, path: Path) -> Optional[np.ndarray]:
        """
        Read a PSFEx .psf file and return the PSF at the tile reference position,
        resampled to the detector pixel grid.

        The *_kernel.fits files that sit beside these are mode rw-rw---- under group
        pepr_gozalias and are not readable by this account, so the .psf files (mode
        rw-rw-r--) are the usable measured PSF here.

        PSFEx stores PSFAXIS3 polynomial basis components of a PSF sampled at
        PSF_SAMP detector pixels per PSF pixel. Component 0 is the constant term,
        i.e. the PSF at (POLZERO1, POLZERO2) -- the tile centre -- which is what we
        want, since the base cutout could have come from anywhere in the tile.
        Sanity check on F150W: PSF_FWHM 2.653 PSF pix * PSF_SAMP 0.564 * 30 mas
        = 45 mas, against ~50 mas expected for NIRCam F150W.
        """
        if not ASTROPY_AVAILABLE or not path.exists():
            return None
        try:
            with fits.open(path, memmap=False) as hdul:
                hdu = hdul[1]
                mask = np.asarray(hdu.data["PSF_MASK"][0], dtype=np.float32)
                if mask.ndim == 3:
                    mask = mask[0]
                samp = float(hdu.header.get("PSF_SAMP", 1.0))
        except Exception:
            return None

        if mask.ndim != 2 or min(mask.shape) < 3:
            return None

        if abs(samp - 1.0) > 1e-3:  # PSF grid is finer than the detector grid
            from scipy.ndimage import zoom
            mask = zoom(mask, samp, order=3).astype(np.float32)

        # keep a generous but bounded support: wings matter, a 113x113 FFT per band does not
        half = min(mask.shape[0], mask.shape[1]) // 2
        keep = min(half, self.kernel_half)
        cy, cx = mask.shape[0] // 2, mask.shape[1] // 2
        mask = mask[cy - keep:cy + keep + 1, cx - keep:cx + keep + 1]

        mask = np.nan_to_num(mask, nan=0.0, posinf=0.0, neginf=0.0)
        total = float(mask.sum())
        return (mask / total).astype(np.float32) if total > 0 else None

    def _load_kernel(self, path: Path) -> Optional[np.ndarray]:
        if not ASTROPY_AVAILABLE or not path.exists():
            return None
        try:
            with fits.open(path, memmap=False) as hdul:
                for hdu in hdul:
                    data = getattr(hdu, "data", None)
                    if data is None:
                        continue
                    arr = np.asarray(data, dtype=np.float32)
                    while arr.ndim > 2:
                        arr = arr[0]
                    if arr.ndim == 2 and min(arr.shape) >= 3:
                        total = float(arr.sum())
                        return arr / total if total > 0 else None
        except Exception:
            return None
        return None

    def get(self, band: str) -> np.ndarray:
        """Return a normalized kernel for `band`, picking a random tile each call."""
        tile = self.rng.choice(self.tiles).name if self.tiles else "gauss"
        key = (tile, band)
        if key in self._cache:
            return self._cache[key]

        kernel, source = None, "gaussian"
        if self.tiles:
            kernel = self._load_kernel(self.tiles_root / tile / f"{band}_kernel.fits")
            if kernel is not None:
                source = "kernel_fits"
            else:
                kernel = self._load_psfex(self.tiles_root / tile / f"{band}.psf")
                if kernel is not None:
                    source = "psfex"

        if kernel is None:
            self.used_fallback = True
            kernel = gaussian_psf(NIRCAM_FWHM_ARCSEC[band], self.pixel_scale)

        self.sources[source] = self.sources.get(source, 0) + 1
        self._cache[key] = kernel
        return kernel


def convolve_fft(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """FFT convolution, kept local so scipy stays the only heavy dependency."""
    from scipy.signal import fftconvolve
    return fftconvolve(image, kernel, mode="same").astype(np.float32)


# =========================================================
# Arc rendering
# =========================================================

class ArcRenderer:
    """Renders the lensed source only (no lens galaxy: that is the real base image)."""

    def render(self, params: Dict[str, float], numpix: int, pixel_scale: float) -> np.ndarray:
        raise NotImplementedError


class AnalyticArcRenderer(ArcRenderer):
    """
    Placeholder. Draws a tangentially elongated arc at the Einstein radius with a
    Gaussian cross-section, plus an optional counter-image.

    This is NOT a lensing calculation -- it produces the right gross geometry so the
    surrounding pipeline can be validated, and is replaced by LenstronomyArcRenderer.
    """

    def render(self, params: Dict[str, float], numpix: int, pixel_scale: float) -> np.ndarray:
        theta_e_pix = float(params["theta_E"]) / pixel_scale
        width_pix = max(1.0, float(params["source_radius"]) / pixel_scale * 2.0)
        pa = float(params["arc_position_angle"])
        span = float(params["arc_span_rad"])
        cy = cx = numpix / 2.0

        yy, xx = np.mgrid[0:numpix, 0:numpix].astype(np.float32)
        dy, dx = yy - cy, xx - cx
        r = np.sqrt(dx ** 2 + dy ** 2)
        phi = np.arctan2(dy, dx)

        radial = np.exp(-0.5 * ((r - theta_e_pix) / width_pix) ** 2)

        def wedge(center_angle: float) -> np.ndarray:
            d = np.arctan2(np.sin(phi - center_angle), np.cos(phi - center_angle))
            return np.exp(-0.5 * (d / (span / 2.0)) ** 2)

        arc = radial * wedge(pa)
        if params.get("counter_image_ratio", 0.0) > 0:
            arc = arc + params["counter_image_ratio"] * radial * wedge(pa + math.pi)

        total = float(arc.sum())
        return (arc / total).astype(np.float32) if total > 0 else arc.astype(np.float32)


class LenstronomyArcRenderer(ArcRenderer):
    """
    Real lensing calculation: SIE (+ external shear) deflector, Sersic source.

    The image plane is ray-shot back to the source plane through the lens equation
    and the source surface brightness is evaluated there, so arc curvature, image
    multiplicity and the counter-image all come out of the geometry rather than being
    drawn by hand. The deflector's own light is NOT rendered -- that is the real base
    cutout.

    The grid is supersampled (default 3x) before binning down, because Einstein arcs
    are thin compared with the 30 mas pixel and a 1x grid aliases them into dashes.

    No PSF is applied here; inject_arc convolves per band with that band's measured
    kernel afterwards.
    """

    def __init__(self, supersample: int = 3):
        from lenstronomy.LensModel.lens_model import LensModel
        from lenstronomy.LightModel.light_model import LightModel

        self.supersample = max(1, int(supersample))
        self.lens = LensModel(["SIE", "SHEAR"])
        self.source = LightModel(["SERSIC_ELLIPSE"])

    def render(self, params: Dict[str, float], numpix: int, pixel_scale: float) -> np.ndarray:
        from lenstronomy.Util import util, param_util

        ss = self.supersample
        x, y = util.make_grid(num_pix=numpix * ss, delta_pix=pixel_scale / ss)

        e1, e2 = param_util.phi_q2_ellipticity(params["lens_phi"], params["lens_q"])
        kwargs_lens = [
            {"theta_E": params["theta_E"], "e1": e1, "e2": e2, "center_x": 0.0, "center_y": 0.0},
            {"gamma1": params["shear_g1"], "gamma2": params["shear_g2"], "ra_0": 0.0, "dec_0": 0.0},
        ]

        se1, se2 = param_util.phi_q2_ellipticity(params["source_phi"], params["source_q"])
        kwargs_source = [{
            "amp": 1.0,
            "R_sersic": params["source_radius"],
            "n_sersic": params["source_n_sersic"],
            "e1": se1, "e2": se2,
            "center_x": params["source_x"],
            "center_y": params["source_y"],
        }]

        beta_x, beta_y = self.lens.ray_shooting(x, y, kwargs_lens)
        flux = self.source.surface_brightness(beta_x, beta_y, kwargs_source)
        img = util.array2image(flux)

        if ss > 1:  # bin the supersampled grid back down to detector pixels
            img = img.reshape(numpix, ss, numpix, ss).mean(axis=(1, 3))

        img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        total = float(img.sum())
        return (img / total).astype(np.float32) if total > 0 else img


def arc_is_lens_like(arc: np.ndarray, theta_e_pix: float, min_flux_frac: float = 0.55,
                     min_span_deg: float = 40.0) -> bool:
    """
    Reject source positions that did not actually produce an arc.

    A source well outside the caustic gives one faint, barely-distorted image, which
    would teach the detector that "a small blob offset from the centre" is a lens --
    exactly the failure mode already seen in the r4 candidate list. Two conditions:
    most of the flux must sit in the annulus around the Einstein radius, and it must
    subtend a real azimuthal span rather than being a point.
    """
    numpix = arc.shape[0]
    cy = cx = numpix / 2.0
    yy, xx = np.mgrid[0:numpix, 0:numpix].astype(np.float32)
    dy, dx = yy - cy, xx - cx
    r = np.sqrt(dx ** 2 + dy ** 2)

    total = float(arc.sum())
    if total <= 0:
        return False

    ann = (r > 0.45 * theta_e_pix) & (r < 1.75 * theta_e_pix)
    if float(arc[ann].sum()) / total < min_flux_frac:
        return False

    # flux-weighted circular spread of the azimuth: |mean(e^{i phi})| -> 1 for a point
    phi = np.arctan2(dy, dx)
    w = arc[ann]
    if w.sum() <= 0:
        return False
    w = w / w.sum()
    c = float((w * np.cos(phi[ann])).sum())
    s = float((w * np.sin(phi[ann])).sum())
    resultant = math.hypot(c, s)
    span_deg = math.degrees(2.0 * math.sqrt(max(0.0, 2.0 * (1.0 - resultant))))
    return span_deg >= min_span_deg


# =========================================================
# Lens parameter sampling
# =========================================================

def sample_lens_params(rng: random.Random, args) -> Dict[str, float]:
    """
    Sample one arc configuration.

    theta_E deliberately does NOT follow the existing simulated catalog. That catalog
    has median 0.562", 54.3% below 0.6" and 12.3% piled up exactly on its 0.300" lower
    bound, i.e. it is dominated by systems at or below the resolution limit. The real
    COWLS validation set is a visually confirmed sample, so it sits at much larger
    separations. Training on near-invisible systems and validating on obvious ones is
    part of why the sim-trained detector does not transfer.

    The flux ratio instead reuses the existing catalog's measured contrast
    (source - lens magnitude: p10 1.01, p50 2.61, p90 4.78 in F150W), expressed as a
    ratio to the base galaxy's own flux so no absolute zero point is needed.
    """
    theta_e = rng.uniform(args.theta_e_min, args.theta_e_max)
    delta_mag = min(max(rng.gauss(args.arc_delta_mag_mean, args.arc_delta_mag_std),
                        args.arc_delta_mag_min), args.arc_delta_mag_max)

    # Source offset is drawn inside a fraction of theta_E because that is roughly
    # where the caustic sits for a moderately elliptical SIE. It is only a proposal:
    # arc_is_lens_like() rejects draws that failed to produce an arc.
    beta_r = theta_e * args.source_offset_frac * math.sqrt(rng.random())
    beta_phi = rng.uniform(0.0, 2.0 * math.pi)

    return {
        "theta_E": theta_e,
        "lens_q": rng.uniform(args.lens_q_min, 0.95),
        "lens_phi": rng.uniform(0.0, math.pi),
        "shear_g1": rng.gauss(0.0, args.shear_std),
        "shear_g2": rng.gauss(0.0, args.shear_std),
        "source_radius": rng.uniform(0.03, 0.18),
        "source_n_sersic": rng.uniform(0.8, 2.5),
        "source_q": rng.uniform(0.5, 1.0),
        "source_phi": rng.uniform(0.0, math.pi),
        "source_x": beta_r * math.cos(beta_phi),
        "source_y": beta_r * math.sin(beta_phi),
        # kept so AnalyticArcRenderer still runs from the same parameter dict
        "arc_position_angle": beta_phi,
        "arc_span_rad": rng.uniform(math.radians(50), math.radians(190)),
        "counter_image_ratio": rng.choice([0.0, 0.15, 0.3, 0.45]),
        "arc_delta_mag": delta_mag,
        "flux_ratio": 10.0 ** (-0.4 * delta_mag),
    }


def render_arc(renderer: ArcRenderer, rng: random.Random, args, numpix: int,
               pixel_scale: float, max_tries: int = 12):
    """
    Draw parameters until the rendered arc passes arc_is_lens_like.

    Returns (arc_unit, params, tries) or (None, params, tries) if every draw failed.
    """
    params = None
    for t in range(1, max_tries + 1):
        params = sample_lens_params(rng, args)
        arc = renderer.render(params, numpix, pixel_scale)
        if float(arc.sum()) <= 0:
            continue
        if not args.require_arc_like:
            return arc, params, t
        if arc_is_lens_like(arc, params["theta_E"] / pixel_scale,
                            min_flux_frac=args.min_annulus_flux_frac,
                            min_span_deg=args.min_arc_span_deg):
            return arc, params, t
    return None, params, max_tries


# =========================================================
# Injection
# =========================================================

def central_flux(band_image: np.ndarray, radius_frac: float = 0.12) -> float:
    """Flux of the central galaxy, used as the brightness reference for the arc."""
    h, w = band_image.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((yy - h / 2.0) ** 2 + (xx - w / 2.0) ** 2)
    core = band_image[r < radius_frac * min(h, w)]
    core = core[np.isfinite(core)]
    if core.size == 0:
        return 0.0
    return float(np.clip(core, 0, None).sum())


def has_central_deflector(base_hwc: np.ndarray, radius_frac: float = 0.15) -> bool:
    """
    Require the cutout's brightest source to sit at the centre.

    The arc is rendered around the image centre, so if the cutout is not actually
    centred on a galaxy the arc lands on empty sky. That would teach the detector
    that a faint curved feature anywhere in the frame is a lens -- a worse version of
    the failure it already has. A minority of the 43k are off-centre or dominated by
    a bright neighbour; those are skipped.
    """
    from scipy.ndimage import gaussian_filter

    stack = np.nansum(np.clip(base_hwc, 0, None), axis=-1)
    if not np.isfinite(stack).any() or stack.max() <= 0:
        return False

    # Smooth before locating the peak: a single hot pixel near the centre otherwise
    # passes a cutout whose actual galaxy sits in a corner, and the arc then renders
    # on empty sky.
    stack = gaussian_filter(np.nan_to_num(stack, nan=0.0), sigma=3.0)
    h, w = stack.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((yy - h / 2.0) ** 2 + (xx - w / 2.0) ** 2)

    peak_y, peak_x = np.unravel_index(int(np.argmax(stack)), stack.shape)
    if r[peak_y, peak_x] >= radius_frac * min(h, w):
        return False

    # and the centre must carry real light, not just be the local maximum of noise
    core = stack[r < 0.12 * min(h, w)]
    outer = stack[r > 0.40 * min(h, w)]
    if core.size == 0 or outer.size < 100:
        return False
    sigma = float(np.std(outer))
    return bool(sigma > 0 and (float(core.max()) - float(np.median(outer))) / sigma > 8.0)


def arc_is_visible(arc_sum: np.ndarray, base_hwc: np.ndarray, mask: np.ndarray,
                   min_snr: float = 3.0) -> bool:
    """
    Require the injected arc to stand above the base image's own noise.

    Without this the sampled contrast happily produces arcs buried in the background:
    the pair is then labelled lens/non-lens on a difference no detector can see, which
    is precisely the defect in the existing simulated catalog.
    """
    if mask.sum() < 20:
        return False
    stack = np.nansum(base_hwc, axis=-1)
    h, w = stack.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((yy - h / 2.0) ** 2 + (xx - w / 2.0) ** 2)
    sky = stack[(r > 0.40 * min(h, w)) & np.isfinite(stack)]
    if sky.size < 100:
        return False
    sigma = float(np.std(sky))
    if sigma <= 0:
        return False
    return float(np.mean(arc_sum[mask > 0])) / sigma >= min_snr


def inject_arc(
    base_hwc: np.ndarray,
    arc_unit: np.ndarray,
    params: Dict[str, float],
    psf: PSFProvider,
    band_color_slope: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return (positive_hwc, arc_mask, summed_arc_flux).

    `arc_unit` is the sum-normalized, PSF-free arc from the renderer. Per band it is scaled to the
    requested fraction of that band's central flux, convolved with that band's PSF and
    added. Bluer bands get a little more flux because lensed sources are typically
    higher redshift and bluer in rest frame than the early-type deflector.
    """
    numpix = base_hwc.shape[0]
    out = base_hwc.astype(np.float32).copy()
    arc_sum = np.zeros((numpix, numpix), dtype=np.float32)

    for idx, band in enumerate(BANDS[: base_hwc.shape[-1]]):
        ref = central_flux(base_hwc[..., idx])
        if ref <= 0:
            continue
        # index 0 is the bluest band; slope > 1 brightens the blue end
        color = band_color_slope ** ((len(BANDS) - 1 - idx) / max(1, len(BANDS) - 1))
        target = ref * params["flux_ratio"] * color
        arc_band = convolve_fft(arc_unit * target, psf.get(band))
        out[..., idx] += arc_band
        arc_sum += arc_band

    peak = float(arc_sum.max())
    mask = (arc_sum > 0.10 * peak).astype(np.uint8) if peak > 0 else np.zeros_like(arc_sum, np.uint8)
    return out, mask, arc_sum


# =========================================================
# Workers
# =========================================================

_W: Dict[str, object] = {}


def _worker_init(args, out_dir: str) -> None:
    """One renderer and one PSF provider per process; both are expensive to build."""
    _W["args"] = args
    _W["out"] = Path(out_dir)
    _W["renderer"] = (LenstronomyArcRenderer(supersample=args.supersample)
                      if args.renderer == "lenstronomy" else AnalyticArcRenderer())
    _W["psf"] = PSFProvider(Path(args.psf_tiles) if args.psf_tiles else None,
                            args.pixel_scale, seed=args.seed)


def _process_one(task: Tuple[int, str]):
    """
    Build one pair and write it. Returns (status, payload).

    Every random draw is keyed off the base's own index, so the output does not
    depend on how many workers ran or in what order they finished.
    """
    i, base_str = task
    args = _W["args"]
    out_dir: Path = _W["out"]
    psf: PSFProvider = _W["psf"]
    renderer: ArcRenderer = _W["renderer"]
    base_path = Path(base_str)

    try:
        base = load_npy_hwc(base_path).astype(np.float32)
        if base.ndim != 3 or base.shape[-1] < len(BANDS) or base.shape[0] != base.shape[1]:
            return "fail", f"{base_path.name}: shape {base.shape}"

        if args.require_central_deflector and not has_central_deflector(base):
            return "offcentre", None

        rng = random.Random(args.seed * 1000003 + i)
        psf.rng.seed(args.seed * 7919 + i)  # deterministic tile choice per base

        positive = mask = None
        params = None
        tries = 0
        for _attempt in range(args.max_contrast_tries):
            arc_unit, params, tries = render_arc(renderer, rng, args, base.shape[0], args.pixel_scale)
            if arc_unit is None:
                continue
            positive, mask, arc_sum = inject_arc(base, arc_unit, params, psf, args.band_color_slope)
            if not args.require_visible_arc or arc_is_visible(arc_sum, base, mask, args.min_arc_snr):
                break
            positive = mask = None
        if positive is None:
            return "reject", None

        pos_name = f"cosmos_lens_{i:06d}.npy"
        neg_name = f"cosmos_nonlens_{i:06d}.npy"
        mask_name = f"cosmos_lens_{i:06d}.png"
        np.save(out_dir / "npy" / pos_name, positive)
        if args.link_negatives:
            # The negative IS the untouched base file. Symlinking instead of copying
            # saves ~33 GB and 23k inodes; the cost is that the dataset breaks if the
            # 54k_cw_candidates directory moves.
            link = out_dir / "npy" / neg_name
            if not link.exists():
                os.symlink(base_path.resolve(), link)
        else:
            np.save(out_dir / "npy" / neg_name, base)
        # The detector looks for segmentation targets at <sim_root>/<mask_kind>/<stem>.png,
        # resizes them bilinearly and then thresholds by percentile. So what ships is the
        # arc's flux image, not a binary mask: a binary one loses its boundary to the
        # resize and can threshold away to nothing for a 4-pixel-wide arc.
        peak = float(arc_sum.max())
        comp = (arc_sum / peak) if peak > 0 else arc_sum
        Image.fromarray((np.clip(comp, 0, 1) * 255).astype(np.uint8)).save(out_dir / MASK_KIND / mask_name)

        row = [i, str(base_path), pos_name, neg_name, mask_name,
               f"{params['theta_E']:.4f}", f"{params['lens_q']:.3f}",
               f"{params['shear_g1']:.4f}", f"{params['shear_g2']:.4f}",
               f"{params['source_x']:.4f}", f"{params['source_y']:.4f}",
               f"{params['source_radius']:.4f}",
               f"{params['arc_delta_mag']:.3f}", f"{params['flux_ratio']:.6f}",
               int(mask.sum()), tries]
        return "ok", row
    except Exception as exc:
        return "fail", f"{base_path.name}: {exc}"


# =========================================================
# Driver
# =========================================================

def select_base_files(args) -> List[Path]:
    search_dir = Path(args.search_dir)
    files = sorted([p for p in search_dir.glob(args.search_pattern) if is_valid_data_file(p)])
    print(f"[INFO] candidate cutouts: {len(files)}")

    id_file = Path(args.elliptical_id_file)
    if id_file.exists():
        raw_ids, int_ids = read_elliptical_ids(id_file)
        files = [p for p in files if file_matches_elliptical_ids(p, raw_ids, int_ids, mode=args.id_filter_mode)]
        print(f"[INFO] after elliptical filter: {len(files)}")
    else:
        print(f"[WARN] elliptical id file missing, using all cutouts: {id_file}")

    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--search-dir", required=True, help="Directory of real 4-band cutouts (the 54k candidates)")
    ap.add_argument("--search-pattern", default="*.npy")
    ap.add_argument("--elliptical-id-file", default="")
    ap.add_argument("--id-filter-mode", default="auto", choices=["auto", "substring", "integer", "none"])
    ap.add_argument("--psf-tiles", default="", help="psf_v5_30mas/tiles; falls back to a Gaussian PSF if unreadable")
    ap.add_argument("--output", required=True)
    ap.add_argument("--n-pairs", type=int, default=20000, help="Number of base cutouts; each yields one positive and one negative")
    ap.add_argument("--holdout-frac", type=float, default=0.10, help="Fraction of bases reserved and never emitted")
    ap.add_argument("--pixel-scale", type=float, default=0.030)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--theta-e-min", type=float, default=0.60,
                    help="Lower bound in arcsec. The existing catalog piles 12.3%% of systems on 0.300\".")
    ap.add_argument("--theta-e-max", type=float, default=2.00)
    # The existing catalog's contrast (p50 2.61, p90 4.78) is deliberately NOT reused.
    # Sampling it produced arcs that broke into two faint blobs against the real
    # background -- the same round-clump morphology the detector already over-predicts.
    # This distribution is shifted brighter so the positives actually carry arc shape;
    # --min-arc-snr enforces it per image regardless.
    ap.add_argument("--arc-delta-mag-mean", type=float, default=1.80, help="Source-lens contrast, magnitudes")
    ap.add_argument("--arc-delta-mag-std", type=float, default=0.90)
    ap.add_argument("--arc-delta-mag-min", type=float, default=0.50)
    ap.add_argument("--arc-delta-mag-max", type=float, default=3.50)
    ap.add_argument("--band-color-slope", type=float, default=1.35)
    ap.add_argument("--renderer", default="lenstronomy", choices=["lenstronomy", "analytic"],
                    help="lenstronomy solves the lens equation; analytic is the old hand-drawn placeholder")
    ap.add_argument("--supersample", type=int, default=3,
                    help="Render on an NxN finer grid then bin down; arcs are thinner than a 30 mas pixel")
    ap.add_argument("--lens-q-min", type=float, default=0.55, help="Minimum SIE axis ratio")
    ap.add_argument("--shear-std", type=float, default=0.03, help="Std of each external shear component")
    ap.add_argument("--source-offset-frac", type=float, default=0.45,
                    help="Source is drawn inside this fraction of theta_E, i.e. near the caustic")
    ap.add_argument("--require-arc-like", dest="require_arc_like", action="store_true", default=True,
                    help="Reject draws that did not produce an arc (default on)")
    ap.add_argument("--no-require-arc-like", dest="require_arc_like", action="store_false")
    ap.add_argument("--min-annulus-flux-frac", type=float, default=0.55,
                    help="Minimum fraction of arc flux inside 0.45-1.75 theta_E")
    ap.add_argument("--min-arc-span-deg", type=float, default=40.0,
                    help="Minimum azimuthal span of the arc")
    ap.add_argument("--require-central-deflector", dest="require_central_deflector",
                    action="store_true", default=True,
                    help="Skip cutouts whose brightest source is not at the centre (default on)")
    ap.add_argument("--no-require-central-deflector", dest="require_central_deflector",
                    action="store_false")
    ap.add_argument("--require-visible-arc", dest="require_visible_arc",
                    action="store_true", default=True,
                    help="Reject arcs buried in the base image noise (default on)")
    ap.add_argument("--no-require-visible-arc", dest="require_visible_arc", action="store_false")
    ap.add_argument("--min-arc-snr", type=float, default=3.0,
                    help="Mean arc flux inside the mask, in units of the base sky sigma")
    ap.add_argument("--max-contrast-tries", type=int, default=8,
                    help="Redraws allowed per base before giving up on a visible arc")
    ap.add_argument("--link-negatives", dest="link_negatives", action="store_true", default=True,
                    help="Symlink each negative to its source cutout instead of copying it (default on)")
    ap.add_argument("--no-link-negatives", dest="link_negatives", action="store_false")
    ap.add_argument("--workers", type=int, default=0,
                    help="Parallel processes; 0 uses every visible core. ~0.9 s per base per core.")
    ap.add_argument("--limit", type=int, default=0, help="Debug: stop after this many pairs")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.output)
    (out_dir / "npy").mkdir(parents=True, exist_ok=True)
    (out_dir / MASK_KIND).mkdir(parents=True, exist_ok=True)

    files = select_base_files(args)
    if not files:
        raise RuntimeError("No base cutouts selected.")

    rng.shuffle(files)
    n_holdout = int(len(files) * args.holdout_frac)
    holdout, usable = files[:n_holdout], files[n_holdout:]
    chosen = usable[: args.n_pairs] if args.n_pairs > 0 else usable
    if args.limit > 0:
        chosen = chosen[: args.limit]

    print(f"[INFO] holdout bases (never emitted): {len(holdout)}")
    print(f"[INFO] bases to inject: {len(chosen)} -> {2 * len(chosen)} training images")

    psf = PSFProvider(Path(args.psf_tiles) if args.psf_tiles else None, args.pixel_scale, seed=args.seed)
    print(f"[INFO] PSF tiles found: {len(psf.tiles)}; astropy available: {ASTROPY_AVAILABLE}")
    if args.psf_tiles and not ASTROPY_AVAILABLE:
        raise RuntimeError("--psf-tiles given but astropy is not importable; the Gaussian fallback "
                           "would silently replace the measured PSF.")

    print(f"[INFO] arc renderer: {args.renderer}")

    manifest = open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8")
    writer = csv.writer(manifest)
    writer.writerow(["index", "base_file", "positive_file", "negative_file", "mask_file",
                     "theta_E", "lens_q", "shear_g1", "shear_g2", "source_x", "source_y",
                     "source_radius", "arc_delta_mag", "flux_ratio", "mask_pixels", "render_tries"])
    print(f"[INFO] segmentation targets -> {out_dir / MASK_KIND} (use --mask-kind {MASK_KIND})")

    n_ok = n_fail = n_reject = n_offcentre = 0
    tasks = [(i, str(p)) for i, p in enumerate(chosen)]
    workers = args.workers if args.workers > 0 else (os.cpu_count() or 1)
    print(f"[INFO] workers: {workers}")

    def record(status, payload):
        nonlocal n_ok, n_fail, n_reject, n_offcentre
        if status == "ok":
            writer.writerow(payload)
            n_ok += 1
            if n_ok % 1000 == 0:
                print(f"[BUILD] {n_ok} pairs written", flush=True)
        elif status == "offcentre":
            n_offcentre += 1
        elif status == "reject":
            n_reject += 1
        else:
            n_fail += 1
            if n_fail <= 5:
                print(f"[WARN] {payload}")

    if workers == 1:
        _worker_init(args, str(out_dir))
        for task in tasks:
            record(*_process_one(task))
    else:
        with Pool(workers, initializer=_worker_init, initargs=(args, str(out_dir))) as pool:
            for status, payload in pool.imap_unordered(_process_one, tasks, chunksize=16):
                record(status, payload)

    manifest.close()

    meta = {
        "n_pairs": n_ok,
        "n_failed": n_fail,
        "n_rejected_no_arc_or_invisible": n_reject,
        "n_skipped_offcentre": n_offcentre,
        "n_holdout": len(holdout),
        "arc_renderer": args.renderer,
        "supersample": args.supersample,
        "psf_tiles": len(psf.tiles),
        "negatives_symlinked": args.link_negatives,
        "astropy_available": ASTROPY_AVAILABLE,
        "theta_E_range": [args.theta_e_min, args.theta_e_max],
        "seed": args.seed,
    }
    (out_dir / "build_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_dir / "holdout_bases.txt").write_text("\n".join(str(p) for p in holdout), encoding="utf-8")

    print(f"[DONE] wrote {n_ok} pairs ({2 * n_ok} images), {n_fail} failed, "
          f"{n_reject} rejected (no arc or invisible), {n_offcentre} skipped as off-centre -> {out_dir}")
    print(f"[DONE] meta: {json.dumps(meta)}")


if __name__ == "__main__":
    main()
