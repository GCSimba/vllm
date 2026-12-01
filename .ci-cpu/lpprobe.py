"""Send one chat completion with logprobs and report whether it finishes in time."""

import sys
import time

import httpx

base, timeout = sys.argv[1], float(sys.argv[2])
model = httpx.get(f"{base}/v1/models").json()["data"][0]["id"]
body = {"model": model, "temperature": 0, "max_tokens": 40, "logprobs": True, "top_logprobs": 2,
        "messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
        "chat_template_kwargs": {"enable_thinking": False}}
for variant, extra in (("no-logprobs", {"logprobs": False, "top_logprobs": None}),
                       ("logprobs-0", {"top_logprobs": 0}),
                       ("logprobs-2", {})):
    t0 = time.time()
    try:
        r = httpx.post(f"{base}/v1/chat/completions", json={**body, **extra}, timeout=timeout)
        print(f"{variant}: status {r.status_code} in {time.time() - t0:.1f}s: {r.text[:300]}", flush=True)
    except httpx.TimeoutException:
        print(f"{variant}: TIMEOUT after {time.time() - t0:.1f}s", flush=True)
        sys.exit(3)
