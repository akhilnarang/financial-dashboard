#!/usr/bin/env bash
# deploy/update.sh: deploy this checkout. pi-assistant's /deploy runs it.
#
# Contract:
#   deploy/update.sh apply <from-hash> <to-hash>
#   - Run from the checkout root, already on <to-hash>. A rollback runs the
#     script of <from-hash> with the hashes swapped, so both directions work.
#   - Exit 0: deployed and healthy. Any other exit: failed, safe to roll back.
#   - The environment is stripped and there is no terminal. Do not prompt and
#     do not print secrets.
#
# Database migrations run in the app at startup (init_db), so the restart
# applies them. There is no separate migration command.
set -euo pipefail
exec 2>&1

UNIT="${UNIT:-financial-dashboard.service}"
HEALTH_URL="${HEALTH_URL:-http://127.0.0.1:8000/auth/login}"
UNIT_FILE="deploy/systemd/financial-dashboard.service"
export PATH="$HOME/.local/bin:$PATH"

if [[ $# -ne 3 || "$1" != "apply" ]]; then
  echo "usage: $0 apply <from-hash> <to-hash>" >&2
  exit 2
fi
from="$2"
to="$3"
echo "deploying ${from:0:7} -> ${to:0:7}"

if [[ ! -d .venv ]] || ! git diff --quiet "$from" "$to" -- pyproject.toml uv.lock; then
  echo "syncing dependencies"
  uv sync --frozen --no-dev
fi

if ! git diff --quiet "$from" "$to" -- "$UNIT_FILE"; then
  echo "installing changed unit file"
  unit_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
  install -d -m 0755 "$unit_dir"
  install -m 0644 "$UNIT_FILE" "$unit_dir/$(basename "$UNIT_FILE")"
  systemctl --user daemon-reload
fi

systemctl --user reload-or-restart "$UNIT"

# The app answers only after startup and migrations finish.
for _ in $(seq 1 30); do
  if curl --silent --fail --max-time 2 --output /dev/null "$HEALTH_URL"; then
    echo "healthy"
    exit 0
  fi
  sleep 2
done
echo "health check failed: $HEALTH_URL"
systemctl --user status --no-pager --lines=20 "$UNIT" || true
exit 1
