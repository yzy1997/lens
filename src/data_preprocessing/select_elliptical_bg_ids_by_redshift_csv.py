#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
select_elliptical_bg_ids_by_redshift_csv.py

CSV variant of select_elliptical_bg_ids_by_redshift.py.

The original script reads a galaxy_catalog.fits file, but on this Mahti
scratch area (/scratch/ituomine/cosmos-web-lens/) only a CSV export
(mock-lens-modeling/galaxy_catalog.csv) is available. This script reproduces
the exact same redshift-dependent Sersic-index selection logic, streaming
the CSV with csv.DictReader instead of loading a FITS table, so it works
without astropy/pandas and without holding the whole 784k-row catalog in
memory at once.

Output (same as the FITS version):
  elliptical_source_ids.txt        one SE++_source_id per line
  elliptical_source_ids_detail.csv detailed table
  selection_summary.txt            human-readable summary
"""

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

REDSHIFT_FILTER_BINS: List[Tuple[float, float, str, str]] = [
    (0.05, 0.4, "F115W", "nsersic_f115w"),
    (0.4, 1.0, "F150W", "nsersic_f150w"),
    (1.0, 3.0, "F277W", "nsersic_f277w"),
    (3.0, 4.0, "F444W", "nsersic_f444w"),
]

FILTER_TO_OPTIONAL_COLS: Dict[str, Dict[str, str]] = {
    "F115W": {"sn": "sn_f115w_tot", "chisq": "reduced_Chisq_f115w", "cas_flag": "cas_flag_f115w"},
    "F150W": {"sn": "sn_f150w_tot", "chisq": "reduced_Chisq_f150w", "cas_flag": "cas_flag_f150w"},
    "F277W": {"sn": "sn_f277w_tot", "chisq": "reduced_Chisq_f277w", "cas_flag": "cas_flag_f277w"},
    "F444W": {"sn": "sn_f444w_tot", "chisq": "reduced_Chisq_f444w", "cas_flag": "cas_flag_f444w"},
}


def to_float(s) -> float:
    try:
        return float(s)
    except (TypeError, ValueError):
        return float("nan")


def finite_positive(x: float) -> bool:
    return x == x and x > 0  # x == x is False for NaN


def choose_redshift(row: Dict[str, str], z_source: str) -> Tuple[float, str]:
    if z_source == "specz":
        return to_float(row["specz"]), "specz"
    if z_source == "LP_zfinal":
        return to_float(row["LP_zfinal"]), "LP_zfinal"
    specz = to_float(row["specz"])
    if finite_positive(specz):
        return specz, "specz"
    return to_float(row["LP_zfinal"]), "LP_zfinal"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CSV variant: select elliptical-like galaxy IDs from galaxy_catalog.csv."
    )
    parser.add_argument("--csv", default="/scratch/ituomine/cosmos-web-lens/mock-lens-modeling/galaxy_catalog.csv")
    parser.add_argument("--out-dir", default="/scratch/ituomine/cosmos-web-lens/results_yangzeyu/elliptical_ids_by_redshift")
    parser.add_argument("--id-col", default="SE++_source_id")
    parser.add_argument("--z-source", choices=["auto", "specz", "LP_zfinal"], default="auto")
    parser.add_argument("--n-threshold", type=float, default=2.5)
    parser.add_argument("--n-max", type=float, default=8.0)
    parser.add_argument("--min-sn", type=float, default=None)
    parser.add_argument("--max-chisq", type=float, default=None)
    parser.add_argument("--require-cas-flag-zero", action="store_true")
    parser.add_argument("--unique", action="store_true")
    args = parser.parse_args()

    csv_path = Path(args.csv).expanduser()
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV file not found: {csv_path}")

    ids_path = out_dir / "elliptical_source_ids.txt"
    detail_path = out_dir / "elliptical_source_ids_detail.csv"
    summary_path = out_dir / "selection_summary.txt"

    seen_ids = set()
    selected_ids: List[str] = []
    n_rows = 0
    valid_z_bin_count = 0
    bin_totals = {f"{lo}-{hi}": 0 for lo, hi, _, _ in REDSHIFT_FILTER_BINS}
    bin_selected = {f"{lo}-{hi}": 0 for lo, hi, _, _ in REDSHIFT_FILTER_BINS}

    with open(csv_path, "r", encoding="utf-8", newline="") as f_in, \
         open(detail_path, "w", newline="", encoding="utf-8") as f_detail:
        reader = csv.DictReader(f_in)
        writer = csv.writer(f_detail)
        writer.writerow([
            args.id_col, "RA_DETEC", "DEC_DETEC", "z_used", "z_origin",
            "selected_filter", "selected_nsersic", "selected_sn_tot",
            "selected_reduced_chisq", "selected_cas_flag",
        ])

        for row in reader:
            n_rows += 1
            gid = row.get(args.id_col, "")
            gid_val = to_float(gid)
            if not (gid_val == gid_val and gid_val > 0):
                continue

            z, z_origin = choose_redshift(row, args.z_source)
            if not (z == z):
                continue

            sel_filter, sel_n_col = None, None
            for z_low, z_high, filt, n_col in REDSHIFT_FILTER_BINS:
                if z_low < z <= z_high:
                    sel_filter, sel_n_col = filt, n_col
                    bin_key = f"{z_low}-{z_high}"
                    bin_totals[bin_key] += 1
                    break
            if sel_filter is None:
                continue
            valid_z_bin_count += 1

            sel_n = to_float(row.get(sel_n_col, ""))
            if not (sel_n == sel_n):
                continue
            if sel_n < args.n_threshold:
                continue
            if args.n_max is not None and args.n_max > 0 and sel_n > args.n_max:
                continue

            opt = FILTER_TO_OPTIONAL_COLS[sel_filter]
            sel_sn = to_float(row.get(opt["sn"], ""))
            sel_chisq = to_float(row.get(opt["chisq"], ""))
            sel_cas = to_float(row.get(opt["cas_flag"], ""))

            if args.min_sn is not None and not (sel_sn == sel_sn and sel_sn >= args.min_sn):
                continue
            if args.max_chisq is not None and not (sel_chisq == sel_chisq and sel_chisq <= args.max_chisq):
                continue
            if args.require_cas_flag_zero and not (sel_cas == sel_cas and sel_cas == 0):
                continue

            bin_key = f"{z_low}-{z_high}"
            bin_selected[bin_key] += 1

            if (not args.unique) or (gid not in seen_ids):
                selected_ids.append(gid)
                seen_ids.add(gid)

            writer.writerow([gid, row.get("RA_DETEC", ""), row.get("DEC_DETEC", ""), z, z_origin,
                              sel_filter, sel_n, sel_sn, sel_chisq, sel_cas])

    with open(ids_path, "w", encoding="utf-8") as f:
        for gid in selected_ids:
            f.write(f"{gid}\n")

    lines = []
    lines.append("Selection summary (CSV variant)")
    lines.append("================================")
    lines.append(f"Input CSV: {csv_path}")
    lines.append(f"Total catalog rows: {n_rows}")
    lines.append(f"ID column: {args.id_col}")
    lines.append(f"Redshift source: {args.z_source}")
    lines.append(f"Sersic threshold: selected_nsersic >= {args.n_threshold}")
    if args.n_max is not None and args.n_max > 0:
        lines.append(f"Sersic upper cut: selected_nsersic <= {args.n_max}")
    lines.append("")
    lines.append(f"Rows within the four redshift/filter bins: {valid_z_bin_count}")
    lines.append(f"Selected elliptical-like rows: {len(selected_ids)}")
    lines.append(f"IDs saved to: {ids_path}")
    lines.append(f"Detailed CSV saved to: {detail_path}")
    lines.append("")
    lines.append("Counts by redshift/filter bin")
    lines.append("------------------------------")
    for z_low, z_high, filt, n_col in REDSHIFT_FILTER_BINS:
        bin_key = f"{z_low}-{z_high}"
        lines.append(f"{filt:5s}  {z_low:g} < z <= {z_high:g}  total={bin_totals[bin_key]:8d}  selected={bin_selected[bin_key]:8d}")
    summary_text = "\n".join(lines) + "\n"
    summary_path.write_text(summary_text, encoding="utf-8")
    print(summary_text)


if __name__ == "__main__":
    main()
