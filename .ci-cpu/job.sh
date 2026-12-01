#!/usr/bin/env bash
# Discovery run: the same differential checks through the Rust frontend.
set -uo pipefail
mkdir -p /tmp/ci-logs
source .ci-cpu/env.sh
git log -1 --format='HEAD %H %s'
ls -la vllm/vllm-rs "$HOME"/venv/lib/python3.12/site-packages/vllm/vllm-rs 2>&1 || true
export VLLM_USE_RUST_FRONTEND=1
SERVE_ARGS="--enforce-eager --max-model-len 4096 --no-enable-prefix-caching --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3"
if ! .ci-cpu/serve.sh /tmp/ci-logs/server-rust.log Qwen/Qwen3-0.6B $SERVE_ARGS; then
    echo "rust frontend server failed"
    exit 1
fi
python .ci-cpu/diffcheck.py http://127.0.0.1:8000 2>&1 | tee /tmp/ci-logs/diffcheck-rust.txt
.ci-cpu/stop.sh
echo "===== server errors"
grep -hE "Traceback|Error|ERROR|panic" /tmp/ci-logs/server-*.log | sort | uniq -c | sort -rn | head -n 40
