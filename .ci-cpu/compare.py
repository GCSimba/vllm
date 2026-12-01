"""Compare recorded non-streaming responses of two frontends.

Usage: python compare.py rec-python.json rec-rust.json
Prints, per request, the JSON paths whose values differ after normalizing
random ids, timestamps and float formatting.
"""

import json
import math
import re
import sys

ID_RE = re.compile(
    r"^(chatcmpl|cmpl|call|chatcmpl-tool|resp|msg|fc|rs|tsc|ctc|toolu|embd|pool|"
    r"classify|score|rerank|tokenize)[-_][A-Za-z0-9_-]+$"
)
DROP_KEYS = {"id", "created", "created_at", "system_fingerprint", "metrics", "signature",
             "call_id", "item_id", "request_id", "completed_at"}


def norm(x):
    if isinstance(x, dict):
        return {k: norm(v) for k, v in sorted(x.items()) if k not in DROP_KEYS}
    if isinstance(x, list):
        return [norm(v) for v in x]
    if isinstance(x, float):
        if not math.isfinite(x) or x == 0:
            return x
        return float(f"{x:.4g}")
    if isinstance(x, str) and ID_RE.match(x):
        return "<ID>"
    return x


def diff(a, b, path="$", out=None):
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                out.append(f"{path}.{k}: only rust={json.dumps(b[k], ensure_ascii=False)[:160]}")
            elif k not in b:
                out.append(f"{path}.{k}: only python={json.dumps(a[k], ensure_ascii=False)[:160]}")
            else:
                diff(a[k], b[k], f"{path}.{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: len python={len(a)} rust={len(b)} "
                       f"python={json.dumps(a, ensure_ascii=False)[:200]} rust={json.dumps(b, ensure_ascii=False)[:200]}")
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out)
    elif a != b:
        out.append(f"{path}: python={json.dumps(a, ensure_ascii=False)[:200]} rust={json.dumps(b, ensure_ascii=False)[:200]}")
    return out


py = json.load(open(sys.argv[1], encoding="utf-8"))
rs = json.load(open(sys.argv[2], encoding="utf-8"))
same = 0
for key in py:
    if key not in rs:
        continue
    a, b = py[key], rs[key]
    test = key.split(" ", 1)[0]
    req = key.split(" ", 2)
    if a["status"] != b["status"]:
        print(f"[DIFF] {test} {req[1]} status python={a['status']} rust={b['status']}")
        print(f"       python: {json.dumps(a['body'], ensure_ascii=False)[:400]}")
        print(f"       rust:   {json.dumps(b['body'], ensure_ascii=False)[:400]}")
        continue
    if a["status"] != 200:
        same += 1
        continue
    d = diff(norm(a["body"]), norm(b["body"]))
    if d:
        print(f"[DIFF] {test} {req[1]} body={req[2][:300]}")
        for line in d[:25]:
            print(f"       {line}")
    else:
        same += 1
print(f"\n{same} identical, {len([k for k in py if k in rs])} compared, "
      f"{len([k for k in py if k not in rs])} python-only, {len([k for k in rs if k not in py])} rust-only")
