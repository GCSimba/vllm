#!/usr/bin/env bash
# Usage: serve.sh <log file> <model> [vllm serve args...]
set -uo pipefail
LOG=$1
shift
MODEL=$1
shift
source .ci-cpu/env.sh
LD_PRELOAD="$CPU_PRELOAD" python -m vllm.entrypoints.cli.main serve "$MODEL" \
    --host 127.0.0.1 --port 8000 "$@" >"$LOG" 2>&1 &
echo $! >/tmp/vllm.pid
for i in $(seq 1 240); do
    if curl -sf http://127.0.0.1:8000/health >/dev/null; then
        echo "server up after $((i * 5))s"
        exit 0
    fi
    if ! kill -0 "$(cat /tmp/vllm.pid)" 2>/dev/null; then
        echo "server died"
        tail -n 120 "$LOG"
        exit 1
    fi
    sleep 5
done
echo "server start timed out"
tail -n 120 "$LOG"
exit 1
