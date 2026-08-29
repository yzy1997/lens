#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
select_elliptical_bg_ids_by_redshift.py

Purpose
-------
Read a COSMOS-Web/JWST galaxy_catalog.fits file and select galaxy IDs
(SE++_source_id by default) whose Sérsic index is consistent with an
early-type / elliptical-like morphology, using the redshift-dependent
NIRCam filter choice described in the paper section:

    F115W for 0.05 < z <= 0.4
    F150W for 0.4  < z <= 1.0
    F277W for 1.0  < z <= 3.0
    F444W for 3.0  < z <= 4.0

For each galaxy, the script chooses the nsersic_* column corresponding
to its redshift bin, then applies a Sérsic-index threshold.

Default elliptical-like criterion:
    selected_nsersic >= 2.5

Outputs
-------
1) elliptical_source_ids.txt
   One selected SE++_source_id per line.

2) elliptical_source_ids_detail.csv
   Detailed table containing ID, RA, DEC, redshift, selected filter,
   selected Sérsic index, and optional quality columns.

3) selection_summary.txt
   Human-readable summary of counts per redshift/filter bin.

Example
-------
python select_elliptical_bg_ids_by_redshift.py \
  --fits /home/yangz2/code/glaxy_classification/jwst-classification/data/galaxy_catalog.fits \
  --out-dir /home/yangz2/code/glaxy_classification/jwst-classification/results/elliptical_ids_by_redshift \
  --n-threshold 2.5

Optional stricter example
------------------------
python select_elliptical_bg_ids_by_redshift.py \
  --fits /home/yangz2/code/glaxy_classification/jwst-classification/data/galaxy_catalog.fits \
  --out-dir /home/yangz2/code/glaxy_classification/jwst-classification/results/elliptical_ids_by_redshift_strict \
  --n-threshold 3.0 \
  --min-sn 20 \
  --max-chisq 5 \
  --require-cas-flag-zero
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from astropy.io import fits


# Redshift-dependent filter selection from the paper text.
# The boolean rule is: z_low < z <= z_high.
REDSHIFT_FILTER_BINS: List[Tuple[float, float, str, str]] = [
    (0.05, 0.4, "F115W", "nsersic_f115w"),
    (0.4, 1.0, "F150W", "nsersic_f150w"),
    (1.0, 3.0, "F277W", "nsersic_f277w"),
    (3.0, 4.0, "F444W", "nsersic_f444w"),
]


FILTER_TO_OPTIONAL_COLS: Dict[str, Dict[str, str]] = {
    "F115W": {
        "rearc": "rearc_f115w",
        "mag": "mag_f115w",
        "sn": "sn_f115w_tot",
        "chisq": "reduced_Chisq_f115w",
        "cas_flag": "cas_flag_f115w",
        "nsersic_err": "nsersic_f115w_err",
        "rearc_err": "rearc_f115w_err",
    },
    "F150W": {
        "rearc": "rearc_f150w",
        "mag": "mag_f150w",
        "sn": "sn_f150w_tot",
        "chisq": "reduced_Chisq_f150w",
        "cas_flag": "cas_flag_f150w",
        "nsersic_err": "nsersic_f150w_err",
        "rearc_err": "rearc_f150w_err",
    },
    "F277W": {
        "rearc": "rearc_f277w",
        "mag": "mag_f277w",
        "sn": "sn_f277w_tot",
        "chisq": "reduced_Chisq_f277w",
        "cas_flag": "cas_flag_f277w",
        "nsersic_err": "nsersic_f277w_err",
        "rearc_err": "rearc_f277w_err",
    },
    "F444W": {
        "rearc": "rearc_f444w",
        "mag": "mag_f444w",
        "sn": "sn_f444w_tot",
        "chisq": "reduced_Chisq_f444w",
        "cas_flag": "cas_flag_f444w",
        "nsersic_err": "nsersic_f444w_err",
        "rearc_err": "rearc_f444w_err",
    },
}


def finite_positive(arr: np.ndarray) -> np.ndarray:
    """Return mask for finite positive values."""
    arr = np.asarray(arr, dtype=float)
    return np.isfinite(arr) & (arr > 0)


def require_columns(colnames: List[str], required: List[str]) -> None:
    missing = [c for c in required if c not in colnames]
    if missing:
        raise KeyError(f"Missing required FITS table columns: {missing}")


def choose_redshift(data, colnames: List[str], z_source: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build redshift vector.

    z_source:
        auto     : use specz if finite and positive, otherwise LP_zfinal
        specz    : use specz only
        LP_zfinal: use LP_zfinal only
    """
    if z_source == "auto":
        require_columns(colnames, ["specz", "LP_zfinal"])
        specz = np.asarray(data["specz"], dtype=float)
        lpz = np.asarray(data["LP_zfinal"], dtype=float)
        use_specz = finite_positive(specz)
        z = np.where(use_specz, specz, lpz)
        z_origin = np.where(use_specz, "specz", "LP_zfinal")
        return z, z_origin

    require_columns(colnames, [z_source])
    z = np.asarray(data[z_source], dtype=float)
    z_origin = np.full(len(z), z_source, dtype=object)
    return z, z_origin


def selected_value_by_filter(data, colnames: List[str], selected_filter: np.ndarray, field_key: str) -> np.ndarray:
    """
    For each row, return a value from the filter-dependent optional column.
    Missing optional columns are returned as NaN.
    """
    out = np.full(len(selected_filter), np.nan, dtype=float)
    for filt, mapping in FILTER_TO_OPTIONAL_COLS.items():
        col = mapping[field_key]
        if col not in colnames:
            continue
        m = selected_filter == filt
        if np.any(m):
            out[m] = np.asarray(data[col], dtype=float)[m]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Select elliptical-like galaxy IDs from galaxy_catalog.fits using "
            "redshift-dependent NIRCam nsersic columns."
        )
    )
    parser.add_argument(
        "--fits",
        default="/home/yangz2/code/glaxy_classification/jwst-classification/data/galaxy_catalog.fits",
        help="Input FITS catalog path.",
    )
    parser.add_argument(
        "--out-dir",
        default="/home/yangz2/code/glaxy_classification/jwst-classification/results/elliptical_ids_by_redshift",
        help="Output directory.",
    )
    parser.add_argument(
        "--id-col",
        default="SE++_source_id",
        help="ID column to save. Default: SE++_source_id.",
    )
    parser.add_argument(
        "--z-source",
        choices=["auto", "specz", "LP_zfinal"],
        default="auto",
        help="Redshift source. auto uses specz when available, otherwise LP_zfinal.",
    )
    parser.add_argument(
        "--n-threshold",
        type=float,
        default=2.5,
        help="Minimum Sérsic index for elliptical-like selection. Common choices: 2.5, 3.0, or 4.0.",
    )
    parser.add_argument(
        "--n-max",
        type=float,
        default=8.0,
        help="Maximum allowed Sérsic index. Set a negative value to disable this cut. Default: 8.0.",
    )
    parser.add_argument(
        "--min-sn",
        type=float,
        default=None,
        help="Optional minimum S/N cut using sn_*_tot in the selected filter.",
    )
    parser.add_argument(
        "--max-chisq",
        type=float,
        default=None,
        help="Optional maximum reduced chi-square cut using reduced_Chisq_* in the selected filter.",
    )
    parser.add_argument(
        "--require-cas-flag-zero",
        action="store_true",
        help="Require cas_flag_* == 0 in the selected filter if the column exists.",
    )
    parser.add_argument(
        "--unique",
        action="store_true",
        help="Save unique IDs only in the TXT file. The detailed CSV still keeps selected catalog rows.",
    )
    args = parser.parse_args()

    fits_path = Path(args.fits).expanduser()
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not fits_path.exists():
        raise FileNotFoundError(f"Input FITS file not found: {fits_path}")

    with fits.open(fits_path, memmap=True) as hdul:
        data = hdul[1].data
        colnames = list(data.names)

        required = [args.id_col, "RA_DETEC", "DEC_DETEC"] + [x[3] for x in REDSHIFT_FILTER_BINS]
        require_columns(colnames, required)

        n_rows = len(data)
        ids = np.asarray(data[args.id_col])
        ra = np.asarray(data["RA_DETEC"], dtype=float)
        dec = np.asarray(data["DEC_DETEC"], dtype=float)
        z, z_origin = choose_redshift(data, colnames, args.z_source)

        selected_filter = np.full(n_rows, "", dtype=object)
        selected_n_col = np.full(n_rows, "", dtype=object)
        selected_n = np.full(n_rows, np.nan, dtype=float)
        valid_z_bin = np.zeros(n_rows, dtype=bool)

        for z_low, z_high, filt, n_col in REDSHIFT_FILTER_BINS:
            m = np.isfinite(z) & (z > z_low) & (z <= z_high)
            selected_filter[m] = filt
            selected_n_col[m] = n_col
            selected_n[m] = np.asarray(data[n_col], dtype=float)[m]
            valid_z_bin |= m

        selected_sn = selected_value_by_filter(data, colnames, selected_filter, "sn")
        selected_chisq = selected_value_by_filter(data, colnames, selected_filter, "chisq")
        selected_cas_flag = selected_value_by_filter(data, colnames, selected_filter, "cas_flag")
        selected_rearc = selected_value_by_filter(data, colnames, selected_filter, "rearc")
        selected_mag = selected_value_by_filter(data, colnames, selected_filter, "mag")
        selected_n_err = selected_value_by_filter(data, colnames, selected_filter, "nsersic_err")
        selected_rearc_err = selected_value_by_filter(data, colnames, selected_filter, "rearc_err")

        # Basic valid ID mask. For integer FITS null values, invalid IDs are usually very negative.
        valid_id = np.isfinite(ids.astype(float)) & (ids.astype(float) > 0)

        mask = valid_id.copy()
        mask &= valid_z_bin
        mask &= np.isfinite(selected_n)
        mask &= selected_n >= args.n_threshold
        if args.n_max is not None and args.n_max > 0:
            mask &= selected_n <= args.n_max

        if args.min_sn is not None:
            mask &= np.isfinite(selected_sn) & (selected_sn >= args.min_sn)

        if args.max_chisq is not None:
            mask &= np.isfinite(selected_chisq) & (selected_chisq <= args.max_chisq)

        if args.require_cas_flag_zero:
            # If cas_flag column exists for the filter, require it to be 0.
            # Rows with missing/NaN cas_flag will not pass this strict option.
            mask &= np.isfinite(selected_cas_flag) & (selected_cas_flag == 0)

        selected_idx = np.where(mask)[0]
        selected_ids = ids[selected_idx]

        if args.unique:
            txt_ids = np.unique(selected_ids)
        else:
            txt_ids = selected_ids

        ids_path = out_dir / "elliptical_source_ids.txt"
        detail_path = out_dir / "elliptical_source_ids_detail.csv"
        summary_path = out_dir / "selection_summary.txt"

        np.savetxt(ids_path, txt_ids, fmt="%s")

        with detail_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                args.id_col,
                "RA_DETEC",
                "DEC_DETEC",
                "z_used",
                "z_origin",
                "selected_filter",
                "selected_n_col",
                "selected_nsersic",
                "selected_nsersic_err",
                "selected_rearc",
                "selected_rearc_err",
                "selected_mag",
                "selected_sn_tot",
                "selected_reduced_chisq",
                "selected_cas_flag",
            ])
            for i in selected_idx:
                writer.writerow([
                    ids[i],
                    ra[i],
                    dec[i],
                    z[i],
                    z_origin[i],
                    selected_filter[i],
                    selected_n_col[i],
                    selected_n[i],
                    selected_n_err[i],
                    selected_rearc[i],
                    selected_rearc_err[i],
                    selected_mag[i],
                    selected_sn[i],
                    selected_chisq[i],
                    selected_cas_flag[i],
                ])

        lines: List[str] = []
        lines.append("Selection summary")
        lines.append("=================")
        lines.append(f"Input FITS: {fits_path}")
        lines.append(f"Total catalog rows: {n_rows}")
        lines.append(f"ID column: {args.id_col}")
        lines.append(f"Redshift source: {args.z_source}")
        lines.append(f"Sérsic threshold: selected_nsersic >= {args.n_threshold}")
        if args.n_max is not None and args.n_max > 0:
            lines.append(f"Sérsic upper cut: selected_nsersic <= {args.n_max}")
        else:
            lines.append("Sérsic upper cut: disabled")
        if args.min_sn is not None:
            lines.append(f"S/N cut: selected sn_*_tot >= {args.min_sn}")
        if args.max_chisq is not None:
            lines.append(f"Reduced chi-square cut: selected reduced_Chisq_* <= {args.max_chisq}")
        if args.require_cas_flag_zero:
            lines.append("CAS flag cut: selected cas_flag_* == 0")
        lines.append("")
        lines.append(f"Rows within the four redshift/filter bins: {int(valid_z_bin.sum())}")
        lines.append(f"Selected elliptical-like rows: {len(selected_idx)}")
        lines.append(f"IDs saved to: {ids_path}")
        lines.append(f"Detailed CSV saved to: {detail_path}")
        lines.append("")
        lines.append("Counts by redshift/filter bin")
        lines.append("----------------------------")
        for z_low, z_high, filt, n_col in REDSHIFT_FILTER_BINS:
            bin_mask = np.isfinite(z) & (z > z_low) & (z <= z_high)
            sel_bin_mask = mask & bin_mask
            lines.append(
                f"{filt:5s}  {z_low:g} < z <= {z_high:g}  "
                f"n_col={n_col:14s}  total={int(bin_mask.sum()):8d}  selected={int(sel_bin_mask.sum()):8d}"
            )
        lines.append("")
        lines.append("Interpretation note")
        lines.append("-------------------")
        lines.append(
            "This is a Sérsic-index-based early-type/elliptical-like candidate selection. "
            "It is not a visually confirmed morphological classification. For a cleaner sample, "
            "consider adding S/N, chi-square, CAS flag, magnitude, or visual-inspection cuts."
        )

        summary_text = "\n".join(lines) + "\n"
        summary_path.write_text(summary_text, encoding="utf-8")
        print(summary_text)


if __name__ == "__main__":
    main()
