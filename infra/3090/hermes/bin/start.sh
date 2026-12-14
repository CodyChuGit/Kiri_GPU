#!/bin/bash
# rt-hermes entrypoint: hermes-gate (:8400) + box-mcp (:8410) + the Hermes gateway
# (API server :8642, webapp :9120, cron ticker). Exits if any of them dies; Kiri restarts the container.
set -uo pipefail
export HOME=${HOME:-/state/home}
mkdir -p "$HOME" /state/work /state/logs /box/exchange/hermes/jobs
[ -f /state/work/AGENTS.md ] || cp /state/seed/AGENTS.md /state/work/AGENTS.md 2>/dev/null || true

hermes-gate /etc/hermes/gate.toml &
GATE=$!
box-mcp 127.0.0.1:8410 &
MCP=$!
# MCP servers must answer before Hermes connects to them.
for i in $(seq 60); do curl -sf -m2 127.0.0.1:8410/healthz >/dev/null && curl -sf -m2 127.0.0.1:8400/health >/dev/null && break; sleep 1; done

/opt/hermes/.venv/bin/hermes gateway run --no-supervise &
GW=$!
# On stop, let the Hermes gateway finish/park its turns first (a SIGKILL mid-turn leaves the
# API session "unknown_execution" until /discard), then stop the Rust services.
stop() {
  kill -TERM $GW 2>/dev/null
  for i in $(seq 50); do kill -0 $GW 2>/dev/null || break; sleep 1; done
  kill $GATE $MCP $GW 2>/dev/null
  exit 0
}
trap stop TERM INT
wait -n $GATE $MCP $GW
echo "rt-hermes: a child exited ($?); stopping" >&2
kill $GATE $MCP $GW 2>/dev/null
exit 1
