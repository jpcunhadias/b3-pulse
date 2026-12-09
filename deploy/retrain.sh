#!/usr/bin/env bash
# The retrain job as the home server runs it: from the weekly systemd timer
# (deploy/install-timer.sh), or by hand inside tmux.
#
#   bash deploy/retrain.sh                                  # refresh the lake, train, promote if it earns it
#   bash deploy/retrain.sh python -m b3_pulse.smoke --require-gpu   # check GPU, lake and MLflow instead
#
# Arguments replace the job's command (`python -m b3_pulse.retrain --require-gpu`).
#
# The server has one GPU and other work uses it. If anything is computing
# on the card, this run is skipped, not queued: it says so, exits 0, and the
# next run is a week later or by hand.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

notify() { # a push to the phone; a missing or failing notifier never fails the job
  if command -v ntfy-send >/dev/null 2>&1; then
    ntfy-send "$@" || true
  fi
}

# One run at a time (the timer and a run by hand could overlap).
exec 9> /tmp/b3-pulse-retrain.lock
if ! flock -n 9; then
  echo "Another retrain is running; not starting a second one."
  exit 0
fi

if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; then
  echo "The GPU is in use; skipping this run:"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
  notify "b3-pulse retrain" "skipped: the GPU was in use"
  exit 0
fi

# After a boot the timer can fire before the shared stack is answering.
# Wait up to five minutes for MLflow; if it never comes, the job fails on
# its own with the real error.
tailscale_ip=$(grep '^TAILSCALE_IP=' .env.server | cut -d= -f2-)
for _ in $(seq 60); do
  curl -sf -o /dev/null --max-time 3 "http://${tailscale_ip}:5000/health" && break
  sleep 5
done

status=0
# -T: no terminal is allocated, so this also runs under systemd.
docker compose -f compose.server.yaml --env-file .env.server run --rm -T train "$@" || status=$?

if [[ $status -eq 0 ]]; then
  notify "b3-pulse retrain" "finished: ${*:-weekly run}"
elif [[ -z "${INVOCATION_ID:-}" ]]; then
  # Run by hand. Under systemd the unit's OnFailure= alert reports it
  # (deploy/install-timer.sh), which also covers a timeout.
  notify -p high -t warning "b3-pulse retrain" "FAILED with exit $status"
fi
exit $status
