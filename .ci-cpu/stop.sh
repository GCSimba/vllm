#!/usr/bin/env bash
set -uo pipefail
if [[ -f /tmp/vllm.pid ]]; then
    PID=$(cat /tmp/vllm.pid)
    kill "$PID" 2>/dev/null || true
    for _ in $(seq 1 60); do
        kill -0 "$PID" 2>/dev/null || break
        sleep 1
    done
    kill -9 "$PID" 2>/dev/null || true
    pkill -9 -f "vllm.entrypoints" 2>/dev/null || true
    rm -f /tmp/vllm.pid
fi
sleep 2
