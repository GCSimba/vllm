#!/usr/bin/env bash
# Discovery run: pooling and speech-to-text consistency checks.
set -uo pipefail
mkdir -p /tmp/ci-logs
source .ci-cpu/env.sh
git log -1 --format='HEAD %H %s'
run_suite() {
    local name=$1 model=$2 suite=$3
    shift 3
    echo "########## $name: $model"
    if .ci-cpu/serve.sh "/tmp/ci-logs/server-$name.log" "$model" --enforce-eager --no-enable-prefix-caching "$@"; then
        python .ci-cpu/poolcheck.py http://127.0.0.1:8000 "$suite" 2>&1 | tee "/tmp/ci-logs/check-$name.txt"
    else
        echo "[FAIL] $name server did not start"
    fi
    .ci-cpu/stop.sh
}
run_suite embed Qwen/Qwen3-Embedding-0.6B embed --runner pooling --convert embed --max-model-len 1024
run_suite rerank BAAI/bge-reranker-base rerank --max-model-len 512
run_suite classify cardiffnlp/twitter-roberta-base-sentiment-latest classify --max-model-len 512
run_suite asr openai/whisper-tiny asr
echo "===== server errors"
grep -hE "Traceback|Error|ERROR" /tmp/ci-logs/server-*.log | sort | uniq -c | sort -rn | head -n 60
