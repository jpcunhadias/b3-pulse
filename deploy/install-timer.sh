#!/usr/bin/env bash
# Installs the weekly retrain on the home server as a systemd timer.
#
# A timer, not a container that stays up to hold a cron table: one less
# thing that can die quietly, and `systemctl list-timers` shows the next
# run next to the nightly backup's.
#
# Writes:
#   /etc/systemd/system/b3-pulse-retrain.service   runs deploy/retrain.sh once
#   /etc/systemd/system/b3-pulse-retrain.timer     Sundays 04:00, server time
#
# Needs sudo (system-wide unit files). From the clone on the server:
#   sudo bash deploy/install-timer.sh
#
# Safe to re-run: both files are rewritten from this script.
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
  echo "Run with sudo: sudo bash $0" >&2
  exit 1
fi

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_AS="${SUDO_USER:?run this through sudo from the account that owns the clone}"

if [[ ! -f "$REPO_DIR/.env.server" ]]; then
  echo "$REPO_DIR/.env.server is missing: deploy the service first (docs/deploy.md)." >&2
  exit 1
fi

# A failed run has to be heard. The server has a template unit that pushes
# a phone alert for any unit that names it in OnFailure=; use it if it is
# there. Without it a failure shows only in `systemctl --failed`.
on_failure=""
if systemctl cat notify-failure@.service >/dev/null 2>&1; then
  on_failure="OnFailure=notify-failure@%n.service"
else
  echo "notify-failure@.service not found: a failed retrain will not push an alert." >&2
fi

cat > /etc/systemd/system/b3-pulse-retrain.service <<UNIT
[Unit]
Description=b3-pulse weekly retrain (GPU job)
After=docker.service
Requires=docker.service
$on_failure

[Service]
Type=oneshot
User=$RUN_AS
WorkingDirectory=$REPO_DIR
ExecStart=/usr/bin/env bash $REPO_DIR/deploy/retrain.sh
# A run that hangs would hold the GPU until someone noticed.
TimeoutStartSec=3h
UNIT

cat > /etc/systemd/system/b3-pulse-retrain.timer <<UNIT
[Unit]
Description=Weekly b3-pulse retrain

[Timer]
# Server time. The market is closed, so Friday's session is final, and it
# is well away from midnight, when the nightly backup runs.
OnCalendar=Sun 04:00
# The server is switched off for days at a time: a run missed while it was
# off happens after the next boot instead of being lost.
Persistent=true

[Install]
WantedBy=timers.target
UNIT

systemctl daemon-reload
systemctl enable --now b3-pulse-retrain.timer
systemctl list-timers b3-pulse-retrain.timer --no-pager
