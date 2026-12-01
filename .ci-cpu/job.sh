#!/usr/bin/env bash
# Discovery run: differential checks against main with Qwen3-0.6B.
set -uo pipefail
mkdir -p /tmp/ci-logs
source .ci-cpu/env.sh
git log -1 --format='HEAD %H %s'
python -c "import vllm, torch; print('vllm', vllm.__file__, vllm.__version__, 'torch', torch.__version__)"
SERVE_ARGS="--enforce-eager --max-model-len 4096 --no-enable-prefix-caching --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3"
if ! .ci-cpu/serve.sh /tmp/ci-logs/server-qwen3.log Qwen/Qwen3-0.6B $SERVE_ARGS; then
    echo "bf16 server failed, retrying with float32"
    .ci-cpu/stop.sh
    .ci-cpu/serve.sh /tmp/ci-logs/server-qwen3-fp32.log Qwen/Qwen3-0.6B $SERVE_ARGS --dtype float32 || exit 1
fi
python .ci-cpu/diffcheck.py http://127.0.0.1:8000 2>&1 | tee /tmp/ci-logs/diffcheck-qwen3.txt
.ci-cpu/stop.sh
echo "===== server errors"
grep -hE "Traceback|Error|ERROR" /tmp/ci-logs/server-*.log | sort | uniq -c | sort -rn | head -n 40
