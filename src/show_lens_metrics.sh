#!/bin/bash
# Show per-epoch training metrics for a lens_v3 run.
#   ./show_lens_metrics.sh                 # default run dir (…_mahti_r4)
#   ./show_lens_metrics.sh <run-dir>       # any run's output dir
#   ./show_lens_metrics.sh <run-dir> -f    # follow: redraw every 30s
RUN="${1:-/scratch/ituomine/cosmos-web-lens/results_yangzeyu/sim_supervised_lens_v3_mahti_r4}"
CSV="$RUN/train_log.csv"

render() {
  [ -f "$CSV" ] || { echo "no train_log.csv yet at $CSV"; return; }
  awk -F, '
    { sub(/\r$/, "") }   # csv.writer emits CRLF; strip CR so the last field name matches
    NR==1 {
      for (i=1;i<=NF;i++) h[$i]=i
      printf "%3s %8s %8s %7s %7s %9s %8s %9s %8s %8s\n",
             "ep","train","val","f1","iou","real_acc","neg_fpr","real_sep","raw","smooth"
      next
    }
    {
      # raw drives checkpoint selection; smoothed only drives early stopping
      raw = ("select_score_raw" in h) ? h["select_score_raw"] : h["select_score"]
      sm  = ("select_score_smoothed" in h) ? h["select_score_smoothed"] : raw
      printf "%3d %8.4f %8.4f %7.4f %7.4f %9.4f %8.4f %9.4f %8.4f %8.4f",
             $(h["epoch"]), $(h["train_loss"]), $(h["val_loss"]), $(h["val_f1"]),
             $(h["val_mask_iou_pos"]), $(h["real_lens_acc"]),
             $(h["real_neg_fpr"]), $(h["real_sep"]), $(raw), $(sm)
      if ($(raw) > best) { best = $(raw); printf "  <- best" }
      printf "\n"
    }' "$CSV"
}

if [ "$2" = "-f" ] || [ "$1" = "-f" ]; then
  while true; do clear; echo "$RUN"; echo; render; sleep 30; done
else
  render
fi
