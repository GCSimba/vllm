# Source me: environment for running vLLM from the checkout on the CPU wheel.
export PATH="$HOME/venv/bin:$HOME/.local/bin:$PATH"
export VIRTUAL_ENV="$HOME/venv"
export PYTHONPATH="${GITHUB_WORKSPACE:-$PWD}"
IOMP_LIB=$(find "$HOME/venv" -name 'libiomp5.so' | head -n1)
TCMALLOC_LIB=$(find /usr/lib -name 'libtcmalloc_minimal.so.4' | head -n1)
export CPU_PRELOAD="$TCMALLOC_LIB:$IOMP_LIB"
export VLLM_CPU_KVCACHE_SPACE=${VLLM_CPU_KVCACHE_SPACE:-4}
export VLLM_CPU_CI_ENV=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false
