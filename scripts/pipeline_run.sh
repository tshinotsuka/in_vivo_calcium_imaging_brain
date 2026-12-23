#!/usr/bin/env bash
# pipeline_run.sh — advance several datasets through the whole pipeline,
# unattended, so the results can be judged the next morning.
#
# This is the "do it" half of the pair; pipeline_status.py is the "look at it"
# half. status reports where each dataset stands, this script moves it on.
#
# Per dataset the steps are, in order:
#   metadata    generate_metadata.py on the NAS copy (skipped if metadata.yaml is there).
#               It runs before the pull because run_suite2p_series.py reads fs,
#               pixel size and channel count from it, and because the NAS copy is
#               the one the workflow treats as authoritative.
#   pull        NAS -> workspace with checksum verification (skipped if raw/ is there)
#   dryrun      run_suite2p_series.py --dry-run; the dataset is skipped if this fails
#   suite2p     run_suite2p_series.py  (GPU, hours)
#   stability   roi_stability.py
#   dff         compute_dff.py --scope acquisition --baseline maximin --neucoeff 0.7
#   spikes      run_suite2p_spikes.py (OASIS on existing traces, tau 0.27, all ROIs)
#   rastermap   run_rastermap.py on those spks
#   events      caiman_events.py (CaImAn constrained AR(2) OASIS; caiman env)
#   meanrun     fig_mean_per_run.py
#   figdff      fig_dff_heatmap.py
#   ratio       fig_roi_ratio_map.py
#   examples    fig_roi_change_examples.py
#
# A step whose output is already there is skipped, so a run that dies at 3am can
# be restarted the next evening and picks up where it stopped. A dataset that
# fails is logged and the next one starts; the run does not stop.
#
# The condition order (--cond) is read from the raw file names: cond-wi gives
# "baseline,wi", cond-vehicleip gives "baseline,vehicleip". A dataset whose raw
# names hold neither is skipped, because guessing the order would silently
# reverse a series.
#
# Usage
#   bash pipeline_run.sh --list                     # what would run, per dataset
#   bash pipeline_run.sh --dry-run <ds> [<ds>...]   # print every command, run none
#   bash pipeline_run.sh <ds> [<ds>...]             # the real thing
#   bash pipeline_run.sh --summary <ds> [<ds>...]   # the morning table only
#   bash pipeline_run.sh --cleanup <ds> [<ds>...]   # free disk after Suite2p
#
# --cleanup removes the workspace copy of raw/ and data_chan2.bin for datasets
# whose Suite2p finished (F.npy present) and whose raw/ is on the NAS. The NAS
# copy is the authoritative one and was verified by checksum at push time, so
# the workspace raw/ is a working copy: Suite2p has already turned it into
# data.bin, which the movies and ROI figures use. data_chan2.bin holds the
# second channel, which this project does not record. To re-run Suite2p with
# other settings, pull the dataset again (about 16 min). --cleanup refuses a
# dataset that has no F.npy or whose NAS raw/ is missing, and prints what it
# frees. Combine with --dry-run to see what it would remove.
#   nohup bash pipeline_run.sh ds1 ds2 > ~/overnight.log 2>&1 &
#
# <ds> is a dataset id, e.g. 20261216_sub-sk64_ses-02.

set -uo pipefail

# ---- configuration -----------------------------------------------------------
PROJECT=2026_aqp4ko_water_intoxication
MODALITY=2photon
CALC_REPO=/media/tshino/DATA/Projects/in_vivo_calcium_imaging_brain
IVWIB_REPO=/media/tshino/DATA/Projects/in_vivo_water_imaging_brain
NAS_ROOT=${NAS_ROOT:-/mnt/nas/tshino/projects}
WS_ROOT=${WS_ROOT:-/media/tshino/DATA/workspace}
ENV_S2P=caimg          # Suite2p, dF/F, Rastermap, figures
ENV_CAIMAN=caiman      # caiman_events.py
ENV_META=ivwib         # generate_metadata.py
NEUCOEFF=0.7
TAU=0.27
MIN_FRAMES=1000
DFF_DIR=dff_acquisition_maximin_r0.7
SPK_DIR=s2p_spikes_std
EV_DIR=caiman_oasis_p2
MIN_FREE_GB=200        # refuse to start a dataset below this much free space

NAS=$NAS_ROOT/$PROJECT/$MODALITY
WS=$WS_ROOT/$PROJECT/$MODALITY
DRY=0; SUMMARY_ONLY=0; LIST_ONLY=0; CLEANUP_ONLY=0
DATASETS=()
for a in "$@"; do
  case "$a" in
    --dry-run) DRY=1 ;;
    --summary) SUMMARY_ONLY=1 ;;
    --list)    LIST_ONLY=1 ;;
    --cleanup) CLEANUP_ONLY=1 ;;
    -*) echo "unknown option: $a" >&2; exit 2 ;;
    *) DATASETS+=("$a") ;;
  esac
done

say() { printf '%s  %s\n' "$(date '+%F %T')" "$*"; }
run() {  # run a command, or print it under --dry-run
  if [ "$DRY" = 1 ]; then printf '    $ %s\n' "$*"; return 0; fi
  say "+ $*"
  "$@"
}
cr() {   # run inside a conda env
  local env=$1; shift
  run conda run --no-capture-output -n "$env" "$@"
}

cond_of() {  # condition order from the raw file names (file_cond, not the corrected condition)
  local raw=$1
  if   compgen -G "$raw/*cond-wi_*" > /dev/null;        then echo "baseline,wi"
  elif compgen -G "$raw/*cond-vehicleip_*" > /dev/null; then echo "baseline,vehicleip"
  elif compgen -G "$raw/*cond-baseline_*" > /dev/null;  then echo "baseline"
  else echo ""; fi
}

free_gb() { df -BG --output=avail "$WS_ROOT" | tail -1 | tr -dc '0-9'; }

# ---- one dataset -------------------------------------------------------------
do_dataset() {
  local ds=$1
  local D=$WS/$ds
  local S2P=$D/work/s2p_series
  local PLANE=$S2P/suite2p/plane0
  local LOG=$D/overnight.log
  local t0=$SECONDS

  say "================ $ds"

  # raw must exist on the NAS
  if [ ! -d "$NAS/$ds/raw" ]; then
    say "SKIP $ds: no raw/ on the NAS"; return 1
  fi

  # metadata, on the NAS copy
  if [ -f "$NAS/$ds/raw/metadata.yaml" ]; then
    say "metadata: exists on the NAS, skipped"
  else
    cr "$ENV_META" python "$IVWIB_REPO/scripts/generate_metadata.py" "$NAS/$ds" \
      || { say "FAIL $ds: generate_metadata"; return 1; }
  fi

  # pull
  if [ -d "$D/raw" ] && [ "$(ls -1 "$D/raw"/*.tif 2>/dev/null | wc -l)" -gt 0 ]; then
    say "pull: already in the workspace, skipped"
    cp -u "$NAS/$ds/raw/metadata.yaml" "$D/raw/" 2>/dev/null || true
  else
    local need; need=$(free_gb)
    if [ "$DRY" = 0 ] && [ "$need" -lt "$MIN_FREE_GB" ]; then
      say "SKIP $ds: only ${need} GB free, need ${MIN_FREE_GB}"; return 1
    fi
    run bash "$IVWIB_REPO/scripts/ops/pull_to_syrah.sh" \
        -p "$PROJECT" -m "$MODALITY" -d "$ds" --verify || { say "FAIL $ds: pull"; return 1; }
  fi

  mkdir -p "$D" 2>/dev/null
  local COND; COND=$(cond_of "$NAS/$ds/raw")
  [ -z "$COND" ] && COND=$(cond_of "$D/raw")
  if [ -z "$COND" ]; then
    say "SKIP $ds: raw names hold neither cond-wi nor cond-vehicleip"; return 1
  fi
  say "cond order: $COND"

  # dry-run gate
    cr "$ENV_S2P" python "$CALC_REPO/scripts/run_suite2p_series.py" \
      --dataset "$D" --cond "$COND" --min-frames "$MIN_FRAMES" --dry-run || { say "FAIL $ds: dry-run"; return 1; }

  # suite2p
  if [ -f "$PLANE/F.npy" ]; then
    say "suite2p: F.npy exists, skipped"
  else
        cr "$ENV_S2P" python "$CALC_REPO/scripts/run_suite2p_series.py" \
        --dataset "$D" --cond "$COND" --min-frames "$MIN_FRAMES" || { say "FAIL $ds: suite2p"; return 1; }
  fi
  [ "$DRY" = 1 ] || [ -f "$PLANE/F.npy" ] || { say "FAIL $ds: no F.npy after suite2p"; return 1; }

  # stability
  cr "$ENV_S2P" python "$CALC_REPO/scripts/roi_stability.py" "$D" || say "WARN $ds: roi_stability"

  # dF/F
  if [ -f "$S2P/$DFF_DIR/dff.npy" ]; then
    say "dff: exists, skipped"
  else
    cr "$ENV_S2P" python "$CALC_REPO/scripts/compute_dff.py" "$D" \
        --scope acquisition --baseline maximin --neucoeff "$NEUCOEFF" || say "WARN $ds: compute_dff"
  fi

  # Suite2p spikes
  if [ -f "$D/work/$SPK_DIR/suite2p/plane0/spks.npy" ]; then
    say "spikes: exists, skipped"
  else
    cr "$ENV_S2P" python "$CALC_REPO/scripts/run_suite2p_spikes.py" \
        --s2p-dir "$PLANE" --out "$D/work/$SPK_DIR" --dataset "$D" \
        --tau "$TAU" --neucoeff "$NEUCOEFF" --baseline maximin --all-roi || say "WARN $ds: spikes"
  fi

  # rastermap
  if [ -f "$D/results/rastermap/rastermap_sort.csv" ]; then
    say "rastermap: exists, skipped"
  else
    cr "$ENV_S2P" python "$CALC_REPO/scripts/run_rastermap.py" "$D" \
        --spks "$D/work/$SPK_DIR/suite2p/plane0" || say "WARN $ds: rastermap"
  fi

  # CaImAn events
  if [ -f "$S2P/$DFF_DIR/$EV_DIR/rate.npy" ]; then
    say "events: exists, skipped"
  else
    cr "$ENV_CAIMAN" python "$CALC_REPO/scripts/caiman_events.py" "$D" || say "WARN $ds: caiman_events"
  fi

  # figures
  cr "$ENV_S2P" python "$CALC_REPO/scripts/fig_mean_per_run.py" \
      --s2p-dir "$PLANE" --dataset "$ds" --out "$D/results/mean_per_run" || say "WARN $ds: mean_per_run"
  cr "$ENV_S2P" python "$CALC_REPO/scripts/fig_dff_heatmap.py" "$D" --sort rastermap \
      || say "WARN $ds: fig_dff_heatmap"
  cr "$ENV_S2P" python "$CALC_REPO/scripts/fig_roi_ratio_map.py" "$D" \
      --events "$S2P/$DFF_DIR/$EV_DIR" --rows "mean dF/F,event rate" || say "WARN $ds: ratio map"
  cr "$ENV_S2P" python "$CALC_REPO/scripts/fig_roi_change_examples.py" "$D" \
      --metric rate --events "$S2P/$DFF_DIR/$EV_DIR" || say "WARN $ds: change examples"

  say "DONE $ds in $(( (SECONDS - t0) / 60 )) min"
  return 0
}

# ---- cleanup -----------------------------------------------------------------
cleanup() {
  local freed=0
  for ds in "$@"; do
    local D=$WS/$ds
    local PLANE=$D/work/s2p_series/suite2p/plane0
    if [ ! -f "$PLANE/F.npy" ]; then
      say "keep $ds: Suite2p has not finished (no F.npy)"; continue
    fi
    if [ "$(ls -1 "$NAS/$ds/raw"/*.tif 2>/dev/null | wc -l)" -eq 0 ]; then
      say "keep $ds: no raw TIFFs on the NAS, so the workspace copy is the only one"; continue
    fi
    for target in "$D/raw" "$PLANE/data_chan2.bin" "$PLANE/Fneu_chan2.npy" "$PLANE/F_chan2.npy"; do
      [ -e "$target" ] || continue
      local gb; gb=$(du -sBG "$target" 2>/dev/null | cut -f1 | tr -dc '0-9')
      say "remove $target (${gb} GB)"
      run rm -rf "$target"
      freed=$(( freed + ${gb:-0} ))
    done
  done
  say "cleanup: about ${freed} GB freed; $(free_gb) GB now free"
}

# ---- morning summary ---------------------------------------------------------
summary() {
  conda run --no-capture-output -n "$ENV_S2P" python - "$WS" "$DFF_DIR" "$SPK_DIR" "$EV_DIR" "$@" <<'PY'
import json, os, sys
import numpy as np
ws, dff_dir, spk_dir, ev_dir, *datasets = sys.argv[1:]
hdr = f"{'dataset':30} {'ROIs':>5} {'corrXY':>7} {'stab r':>7} {'dF/F%':>6} {'Hz r1':>6} {'Hz r4-6':>8} {'figs':>5}"
print(hdr); print("-" * len(hdr))
for ds in datasets:
    D = os.path.join(ws, ds); S = os.path.join(D, "work/s2p_series")
    plane = os.path.join(S, "suite2p/plane0")
    row = {k: "-" for k in ("ROIs", "corrXY", "stab", "dff", "hz1", "hz46", "figs")}
    try:
        ops = np.load(os.path.join(plane, "ops.npy"), allow_pickle=True).item()
        row["corrXY"] = f"{np.mean(ops['corrXY']):.4f}"
        row["ROIs"] = str(np.load(os.path.join(plane, "stat.npy"), allow_pickle=True).shape[0])
    except Exception:
        pass
    try:
        with open(os.path.join(D, "results/roi_stability/roi_stability.json")) as fh:
            st = json.load(fh)
        rs = [a.get("median_r") for a in st.get("acquisitions", []) if a.get("median_r")]
        if rs: row["stab"] = f"{min(rs):.2f}"
    except Exception:
        pass
    try:
        d = np.load(os.path.join(S, dff_dir, "dff.npy"), mmap_mode="r")
        row["dff"] = f"{float(np.nanmedian(np.asarray(d[:, ::97]))):.1f}"
    except Exception:
        pass
    try:
        rate = np.load(os.path.join(S, dff_dir, ev_dir, "rate.npy"))
        row["hz1"] = f"{np.nanmedian(rate[:, 0]):.2f}"
        row["hz46"] = f"{np.nanmedian(rate[:, 3:6]):.2f}"
    except Exception:
        pass
    figs = sum(os.path.isdir(os.path.join(D, "results", f)) for f in
               ("mean_per_run", "fig_dff", "roi_ratio", "roi_change_examples", "rastermap"))
    row["figs"] = f"{figs}/5"
    print(f"{ds:30} {row['ROIs']:>5} {row['corrXY']:>7} {row['stab']:>7} "
          f"{row['dff']:>6} {row['hz1']:>6} {row['hz46']:>8} {row['figs']:>5}")
print("\ncorrXY: registration match with the shared reference (low = check the session)")
print("stab r: lowest median ROI correlation across runs")
print("dF/F%: median dF/F over the session;  Hz: median event rate, run 1 vs runs 4-6")
PY
}

# ---- main --------------------------------------------------------------------
if [ ${#DATASETS[@]} -eq 0 ] && [ "$LIST_ONLY" = 0 ]; then
  echo "give at least one dataset id, or --list" >&2; exit 2
fi

if [ "$LIST_ONLY" = 1 ]; then
  printf '%-30s %-22s %s\n' dataset state cond
  for p in "$NAS"/2026*_sub-*; do
    ds=$(basename "$p")
    state=not-pulled
    [ -d "$WS/$ds/raw" ] && state=pulled
    [ -f "$WS/$ds/work/s2p_series/suite2p/plane0/F.npy" ] && state=suite2p-done
    printf '%-30s %-22s %s\n' "$ds" "$state" "$(cond_of "$p/raw")"
  done
  exit 0
fi

if [ "$SUMMARY_ONLY" = 1 ]; then summary "${DATASETS[@]}"; exit 0; fi
if [ "$CLEANUP_ONLY" = 1 ]; then cleanup "${DATASETS[@]}"; exit 0; fi

say "overnight run: ${#DATASETS[@]} dataset(s), $(free_gb) GB free"
ok=(); bad=()
for ds in "${DATASETS[@]}"; do
  if do_dataset "$ds"; then ok+=("$ds"); else bad+=("$ds"); fi
done
say "finished: ${#ok[@]} ok, ${#bad[@]} failed${bad:+ (${bad[*]})}"
echo
summary "${DATASETS[@]}"
