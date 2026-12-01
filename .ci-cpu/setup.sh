#!/usr/bin/env bash
# Install the vLLM CPU wheel and overlay this checkout's Python sources on it.
set -euxo pipefail
WHEEL_COMMIT=${WHEEL_COMMIT:-94e09ea83c2bc6fcdf169fe80694dfb9b97f14c1}
TRITON_CPU_WHEEL=${TRITON_CPU_WHEEL:-https://github.com/triton-lang/triton-cpu/releases/download/v3.8.0/triton-3.8.0+cpu-cp312-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl}

sudo apt-get update -y >/dev/null
sudo apt-get install -y --no-install-recommends libnuma1 libtcmalloc-minimal4 >/dev/null
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv "$HOME/venv" --python 3.12
export VIRTUAL_ENV="$HOME/venv"
uv pip install vllm "triton @ ${TRITON_CPU_WHEEL}" \
    --extra-index-url "https://wheels.vllm.ai/${WHEEL_COMMIT}/cpu" \
    --index-strategy first-index --torch-backend cpu
uv pip install pytest pytest-asyncio pytest-timeout tblib anthropic httpx requests
"$HOME/venv/bin/python" .ci-cpu/overlay.py
echo "csrc changes between the wheel commit and HEAD:"
git fetch --quiet --depth=200 https://github.com/vllm-project/vllm.git "$WHEEL_COMMIT" || true
git diff --stat "$WHEEL_COMMIT" HEAD -- csrc cmake CMakeLists.txt || true
