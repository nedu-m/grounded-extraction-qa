#!/bin/bash
set -e
uvicorn geq.api:app --host 127.0.0.1 --port 8099 --no-server-header &
app_pid=$!
caddy run --config /app/Caddyfile --adapter caddyfile &
proxy_pid=$!
trap 'kill -TERM "$app_pid" "$proxy_pid" 2>/dev/null || true; wait || true' EXIT
trap 'exit 0' TERM INT
wait -n "$app_pid" "$proxy_pid"
