#!/bin/bash
# Usage: ac_year_controller.sh CONFIG   (normally as a Slurm job; see below)
#
# Idempotent controller for a year-long alternating-code analysis on one
# node. Each pass reads the completion markers of every day in DAYS_FILE
# (one YYYYMMDD per line), submits the next stage of the earliest days
# through ac_year_stage.sh within per-stage limits, writes status.txt and
# resubmits itself to run again after PERIOD. Stage order per day:
#   fit -> shared -> smooth -> cov
#                           -> visit (needs smooth of the day and of its listed
#                                     calendar neighbours, for the H+ time spline)
# With TRI_BIN configured, each completed visit day also feeds a three-site fit.
# Daily three-site outputs are published under exports/tristatic/YYYYMM/.
# shared is the first 30 min sweep; smooth repeats it with the temporal H+
# prior from the first sweep's neighbouring windows.
# and a monthly export once every listed day of a month is finished.
# A stage that fails is retried up to MAX_ATTEMPTS times and then
# recorded in failed.txt; days after it continue. Touch YEAR_ROOT/STOP to
# end the self-resubmission; touch YEAR_ROOT/PAUSE_<stage> to stop new
# submissions of that stage only.
#
# CONFIG (shell syntax, kept beside the run rather than in the repository)
# defines YEAR_ROOT RAW_ROOT L2_DIR DAYS_FILE BIN PYTHON SLURM_BIN WORKSPACE
# NODE and optionally EXTRA_NODES (or EXTRA_NODE EXTRA_CORES) PARTITION MAX_FIT MAX_SHARED
# MAX_SMOOTH MAX_COV MAX_VISIT LOOKAHEAD MAX_ATTEMPTS PERIOD. Requires YEAR_ROOT/references/COMPLETE.
# EXTRA_NODES lists node:cores budgets, e.g. "node03:96 node02:96". A stage job goes to
# the first listed node where this run's jobs stay within the budget and the cores are
# idle, else to NODE. Each pass also moves pending stage jobs that wait for cores to
# such a node, so a job queued behind a busy node does not stay there.
set -uo pipefail   # no -e: a pass continues past individual failures
config=$(readlink -f "${1:?config}")
source "$config"
R=$YEAR_ROOT S=$SLURM_BIN
: "${PARTITION:=node}" "${MAX_FIT:=2}" "${MAX_SHARED:=2}" "${MAX_SMOOTH:=2}" "${MAX_COV:=1}" "${MAX_VISIT:=2}"
: "${LOOKAHEAD:=6}" "${MAX_ATTEMPTS:=3}" "${PERIOD:=15}"
mkdir -p "$R/logs" "$R/state"
exec 9>"$R/controller.lock"
flock -n 9 || { echo "controller already running"; exit 0; }
resubmit() {
  [ -f "$R/STOP" ] && return
  [ -n "$("$S/squeue" -h -u "$USER" -n y25ctl -t PD -o %i)" ] && return
  "$S/sbatch" --parsable -p "$PARTITION" -N1 -w "$NODE" -J y25ctl --dependency=singleton --begin=now+${PERIOD}minutes \
    -n1 -c1 --mem=2G -o "$R/logs/controller-%j.out" "$WORKSPACE/operations/ac_year_controller.sh" "$config" >/dev/null
}
# Resubmit even when a pass stops on an error, so the chain never ends silently.
trap resubmit EXIT
cd "$WORKSPACE"
# Jobs submitted from the controller's own allocation must not inherit it.
unset $(compgen -v SLURM_)
mapfile -t days < <(grep -E '^[0-9]{8}$' "$DAYS_FILE")
declare -A listed
for d in "${days[@]}"; do listed[$d]=1; done
queued=$("$S/squeue" -h -u "$USER" -o %j)
inq() { grep -qx "$1" <<<"$queued"; }
nq() { grep -c "^y25$1-" <<<"$queued" || true; }
done_() { case $1 in
  fit) [ -f "$R/$2-v3all/COMPLETE" ];; shared) [ -f "$R/$2-v3shared/COMPLETE" ];;
  smooth) [ -f "$R/$2-v3smooth/COMPLETE" ];;
  cov) [ -f "$R/$2-v3shared-cov/COMPLETE" ];; visit) [ -f "$R/$2-v3allvisit-joint/COMPLETE" ];;
  tri) [ -f "$R/tristatic/$2/COMPLETE" ];;
  export) [ -f "$R/exports/$2.COMPLETE" ];; esac; }
attempts() { cat "$R/state/$2.$1" 2>/dev/null || echo 0; }
gave_up() { ! done_ "$1" "$2" && ! inq "y25$1-$2" && [ "$(attempts "$1" "$2")" -ge "$MAX_ATTEMPTS" ]; }
# Stage finished, or abandoned after MAX_ATTEMPTS: later work no longer waits for it.
settled() { done_ "$1" "$2" || gave_up "$1" "$2"; }
# Nothing more will run for the day.
finished() { gave_up fit "$1" || gave_up shared "$1" || gave_up smooth "$1" || { settled visit "$1" && settled cov "$1"; }; }
# Cores requested by sbatch resource arguments (tasks times CPUs per task).
cores_of() {
  local t=1 c=1 a
  while [ $# -gt 0 ]; do a=$1; shift
    case $a in --ntasks=*) t=${a#*=};; -n) t=$1; shift;; --cpus-per-task=*) c=${a#*=};; -c) c=$1; shift;; -n?*) t=${a#-n};; -c?*) c=${a#-c};; esac
  done
  echo $((t * c))
}
extra_nodes() { echo "${EXTRA_NODES:-${EXTRA_NODE:+$EXTRA_NODE:${EXTRA_CORES:-0}}}"; }
idle_on() { "$S/sinfo" -h -N -n "$1" -o %C | awk -F/ '{print $2+0}'; }
# Node for a job of $1 cores: the first EXTRA_NODES entry, other than $2, within its
# budget and with the cores idle; else NODE.
pick_node() {
  local e n budget mine
  for e in $(extra_nodes); do
    n=${e%%:*} budget=${e#*:}
    [ "$n" = "${2:-}" ] && continue
    mine=$("$S/squeue" -h -u "$USER" -o "%C %n %N" | awk -v n="$n" '$2==n||$3==n{s+=$1}END{print s+0}')
    if [ $((mine + $1)) -le "$budget" ] && [ "$1" -le "$(idle_on "$n")" ]; then echo "$n"; return; fi
  done
  echo "$NODE"
}
# Move this run's pending stage jobs that wait for cores to a node that has them idle.
rebalance() {
  [ -n "$(extra_nodes)" ] || return 0
  local id name c req reason node
  while read -r id name c req reason; do
    [ "$name" = y25ctl ] && continue
    case $reason in Resources|Priority|ReqNodeNotAvail*) ;; *) continue;; esac
    node=$(pick_node "$c" "$req")
    [ "$node" = "$req" ] && continue
    [ "$node" = "$NODE" ] && [ "$(idle_on "$NODE")" -lt "$c" ] && continue
    "$S/scontrol" update JobId="$id" ReqNodeList="$node" \
      && echo "$(date -u +%FT%TZ) move $name job $id $req -> $node" >>"$R/logs/controller-submissions.log"
  done < <("$S/squeue" -h -u "$USER" -t PD -o "%i %j %C %n %r" | grep ' y25')
}
rebalance
submit() { # stage key sbatch-resources...
  local stage=$1 key=$2; shift 2
  local n; n=$(attempts "$stage" "$key")
  echo $((n + 1)) >"$R/state/$key.$stage"
  local node; node=$(pick_node "$(cores_of "$@")")
  local id; id=$("$S/sbatch" --parsable --export=ALL -p "$PARTITION" -N1 -w "$node" -J "y25$stage-$key" \
    -o "$R/logs/$stage-$key-%j.out" "$@" operations/ac_year_stage.sh "$config" "$stage" "$key")
  echo "$(date -u +%FT%TZ) submit $stage $key job $id attempt $((n + 1)) node $node" >>"$R/logs/controller-submissions.log"
  queued="$queued"$'\n'"y25$stage-$key"
}
eligible() { # stage day: prerequisites met, not finished, not queued, attempts left
  local s=$1 d=$2
  if [ "$s" = tri ] && [ -f "$R/tristatic/$d/NO_REMOTE" ]; then return 1; fi
  [ -f "$R/PAUSE_$s" ] && return 1
  done_ "$s" "$d" && return 1
  inq "y25$s-$d" && return 1
  [ "$(attempts "$s" "$d")" -ge "$MAX_ATTEMPTS" ] && return 1
  case $s in
    fit) return 0;;
    shared) done_ fit "$d";;
    smooth) done_ shared "$d";;
    cov) done_ smooth "$d";;
    tri) done_ visit "$d";;
    visit)
      done_ smooth "$d" || return 1
      local x
      for x in $(date -u -d "$d -1 day" +%Y%m%d) $(date -u -d "$d 1 day" +%Y%m%d); do
        [ -n "${listed[$x]:-}" ] && ! settled smooth "$x" && return 1
      done
      return 0;;
  esac
}
[ -f "$R/references/COMPLETE" ] || echo "waiting for IRI references"
if [ -f "$R/references/COMPLETE" ]; then
  # Latest stages first so that started days finish before new ones begin.
  if [ -n "${TRI_BIN:-}" ]; then
    # Restore a missing export link after a completed run or a storage remount.
    for d in "${days[@]}"; do
      if done_ tri "$d" && [ -s "$R/tristatic/$d/joint-fit.h5" ] && [ ! -e "$R/exports/tristatic/${d:0:6}/$d" ]; then
        mkdir -p "$R/exports/tristatic/${d:0:6}"
        ln -sfn "$R/tristatic/$d" "$R/exports/tristatic/${d:0:6}/$d"
      fi
    done
    for d in "${days[@]}"; do
      [ "$(nq tri)" -lt "${MAX_TRI:-1}" ] || break
      eligible tri "$d" && submit tri "$d" -n1 -c "${TRI_CPUS:-4}" --mem=12G
    done
  fi
  for d in "${days[@]}"; do [ "$(nq visit)" -lt "$MAX_VISIT" ] || break
    eligible visit "$d" && submit visit "$d" --ntasks="${VISIT_RANKS:-32}" --cpus-per-task="${VISIT_THREADS:-2}" --mem=60G; done
  for d in "${days[@]}"; do [ "$(nq cov)" -lt "$MAX_COV" ] || break
    eligible cov "$d" && submit cov "$d" --ntasks=12 --cpus-per-task=4 --mem=72G --nice=50; done
  for d in "${days[@]}"; do [ "$(nq smooth)" -lt "$MAX_SMOOTH" ] || break
    eligible smooth "$d" && submit smooth "$d" --ntasks=24 --cpus-per-task=2 --mem=100G --nice=75; done
  for d in "${days[@]}"; do [ "$(nq shared)" -lt "$MAX_SHARED" ] || break
    eligible shared "$d" && submit shared "$d" --ntasks=24 --cpus-per-task=2 --mem=100G --nice=100; done
  # Fitted days still waiting for their visit fits bound how far fits run ahead.
  ahead=0
  for d in "${days[@]}"; do done_ fit "$d" && ! finished "$d" && ahead=$((ahead + 1)); done
  for d in "${days[@]}"; do
    [ "$(nq fit)" -lt "$MAX_FIT" ] && [ $((ahead + $(nq fit))) -lt "$LOOKAHEAD" ] || break
    eligible fit "$d" && submit fit "$d" --ntasks="${GATED_RANKS:-48}" --cpus-per-task=1 --mem=48G --nice=200
  done
  for m in $(printf '%s\n' "${days[@]}" | cut -c1-6 | sort -u); do
    all=1
    for d in "${days[@]}"; do
      [ "${d:0:6}" = "$m" ] || continue
      finished "$d" || all=0
    done
    [ $all = 1 ] && ! done_ export "$m" && ! inq "y25export-$m" && [ "$(attempts export "$m")" -lt "$MAX_ATTEMPTS" ] \
      && submit export "$m" -n1 -c4 --mem=32G
  done
fi
# Status summary.
{
  echo "updated $(date -u +%FT%TZ)  days ${#days[@]}"
  stages=(fit shared smooth cov visit); [ -z "${TRI_BIN:-}" ] || stages+=(tri)
  for s in "${stages[@]}"; do
    c=0 f=0; for d in "${days[@]}"; do done_ $s "$d" && c=$((c + 1)); gave_up $s "$d" && f=$((f + 1)); done
    echo "$s complete $c failed $f queued $(nq $s)"
  done
  if [ -n "${TRI_BIN:-}" ]; then echo "tri days without remote recordings $(find "$R/tristatic" -name NO_REMOTE 2>/dev/null | wc -l)"; fi
  echo "exports $(ls "$R"/exports/*.COMPLETE 2>/dev/null | wc -l)"
} >"$R/status.txt"
: >"$R/failed.txt"
for d in "${days[@]}"; do for s in "${stages[@]}"; do gave_up $s "$d" && echo "$s $d" >>"$R/failed.txt"; done; done
cat "$R/status.txt"
