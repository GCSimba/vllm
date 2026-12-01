#!/usr/bin/env bash
# Parity run: identical requests against the Python and the Rust frontend.
set -uo pipefail
mkdir -p /tmp/ci-logs
source .ci-cpu/env.sh
uv pip install --quiet py-spy || true
git log -1 --format='HEAD %H %s'
SERVE_ARGS="--enforce-eager --max-model-len 4096 --no-enable-prefix-caching --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3"
MODEL=Qwen/Qwen3-0.6B

dump_stacks() {
    for pid in $(pgrep -f "python|VLLM|vllm"); do
        echo "----- py-spy $pid: $(tr '\0' ' ' </proc/$pid/cmdline | cut -c1-120)"
        sudo "$HOME/venv/bin/py-spy" dump --pid "$pid" 2>&1 | head -n 60
    done
}

echo "########## rust frontend: logprobs probe"
export VLLM_USE_RUST_FRONTEND=1
if .ci-cpu/serve.sh /tmp/ci-logs/server-rust-probe.log $MODEL $SERVE_ARGS; then
    if ! python .ci-cpu/lpprobe.py http://127.0.0.1:8000 120; then
        dump_stacks 2>&1 | tee /tmp/ci-logs/stacks-rust-probe.txt
    fi
fi
.ci-cpu/stop.sh

echo "########## rust frontend: checks"
if .ci-cpu/serve.sh /tmp/ci-logs/server-rust.log $MODEL $SERVE_ARGS; then
    DIFFCHECK_SKIP='logprobs' DIFFCHECK_RECORD=/tmp/ci-logs/rec-rust.json \
        timeout 3000 python .ci-cpu/diffcheck.py http://127.0.0.1:8000 chat tokenize cmpl responses 2>&1 | tee /tmp/ci-logs/diffcheck-rust.txt
fi
.ci-cpu/stop.sh
unset VLLM_USE_RUST_FRONTEND

echo "########## python frontend: checks"
if .ci-cpu/serve.sh /tmp/ci-logs/server-python.log $MODEL $SERVE_ARGS; then
    python .ci-cpu/lpprobe.py http://127.0.0.1:8000 120
    DIFFCHECK_SKIP='logprobs' DIFFCHECK_RECORD=/tmp/ci-logs/rec-python.json \
        timeout 3000 python .ci-cpu/diffcheck.py http://127.0.0.1:8000 chat tokenize cmpl responses 2>&1 | tee /tmp/ci-logs/diffcheck-python.txt
fi
.ci-cpu/stop.sh

echo "########## parity"
python .ci-cpu/compare.py /tmp/ci-logs/rec-python.json /tmp/ci-logs/rec-rust.json 2>&1 | tee /tmp/ci-logs/parity.txt
echo "===== server errors"
grep -hE "Traceback|Error|ERROR|panic" /tmp/ci-logs/server-*.log | sort | uniq -c | sort -rn | head -n 60
