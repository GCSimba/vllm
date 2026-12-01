"""Consistency checks for pooling and speech-to-text endpoints.

Usage: python poolcheck.py <base_url> <suite>   suite in {embed, rerank, classify, asr}
Each check compares requests that must agree and reports mismatches.
"""

import base64
import json
import math
import sys
import traceback

import httpx
import numpy as np

BASE = sys.argv[1]
SUITE = sys.argv[2]
client = httpx.Client(base_url=BASE, timeout=900)
FAILS: list[str] = []
_MODEL = None


def model_name():
    global _MODEL
    if _MODEL is None:
        _MODEL = client.get("/v1/models").json()["data"][0]["id"]
    return _MODEL


def post(path, body):
    r = client.post(path, json=body)
    try:
        return r.status_code, r.json()
    except Exception:
        return r.status_code, r.text


def report(name, problems):
    detail = "; ".join(problems)
    print(f"[{'OK  ' if not problems else 'FAIL'}] {name} {detail[:2500]}", flush=True)
    if problems:
        FAILS.append(f"{name}: {detail[:600]}")


def cos(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def close(a, b, tol=1e-3):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return a.shape == b.shape and float(np.max(np.abs(a - b))) <= tol


def ok(status, body, problems, what):
    if status != 200:
        problems.append(f"{what}: status {status} {str(body)[:300]}")
        return False
    return True


TEXTS = ["The quick brown fox jumps over the lazy dog.",
         "vLLM is a fast and easy-to-use library for LLM inference and serving.",
         "Paris is the capital of France."]


# ------------------------------------------------------------- embeddings
def embed(inp, **kw):
    s, r = post("/v1/embeddings", {"model": model_name(), "input": inp, **kw})
    return s, r


def vecs(r):
    return [d["embedding"] for d in sorted(r["data"], key=lambda d: d["index"])]


def embed_checks():
    p = []
    s, batch = embed(TEXTS)
    if not ok(s, batch, p, "batch"):
        report("embed/batch", p)
        return
    singles, tok_sum = [], 0
    for t in TEXTS:
        s1, r1 = embed(t)
        if ok(s1, r1, p, "single"):
            singles.append(vecs(r1)[0])
            tok_sum += r1["usage"]["prompt_tokens"]
    for i, (a, b) in enumerate(zip(vecs(batch), singles)):
        if cos(a, b) < 0.9999:
            p.append(f"[{i}] batch vs single cos={cos(a, b):.6f}")
    if batch["usage"]["prompt_tokens"] != tok_sum:
        p.append(f"usage batch={batch['usage']['prompt_tokens']} sum singles={tok_sum}")
    report("embed/batch-vs-single", p)
    ref = vecs(batch)

    p = []
    norms = [float(np.linalg.norm(v)) for v in ref]
    if any(abs(n - 1) > 1e-3 for n in norms):
        p.append(f"default embeddings not normalized: {norms}")
    report("embed/normalized", p)

    # tokenize counts vs usage, and token-id input vs text input
    p = []
    for i, t in enumerate(TEXTS):
        s, tok = post("/tokenize", {"model": model_name(), "prompt": t})
        if not ok(s, tok, p, "tokenize"):
            continue
        s, r = embed(t)
        if ok(s, r, p, "embed") and tok["count"] != r["usage"]["prompt_tokens"]:
            p.append(f"[{i}] tokenize={tok['count']} usage={r['usage']['prompt_tokens']}")
        s, rid = embed(tok["tokens"])
        if ok(s, rid, p, "embed ids") and cos(vecs(rid)[0], ref[i]) < 0.9999:
            p.append(f"[{i}] token-id input cos={cos(vecs(rid)[0], ref[i]):.6f}")
    report("embed/tokenize-and-ids", p)

    p = []
    s, r = embed(TEXTS, encoding_format="base64")
    if ok(s, r, p, "base64"):
        for i, d in enumerate(sorted(r["data"], key=lambda d: d["index"])):
            v = np.frombuffer(base64.b64decode(d["embedding"]), dtype="<f4")
            if not close(v, ref[i], 1e-5):
                p.append(f"[{i}] base64 differs (len {len(v)} vs {len(ref[i])})")
    for dt, npdt in (("float16", "<f2"), ("float32", "<f4")):
        s, r = embed(TEXTS[0], encoding_format="base64", embed_dtype=dt)
        if ok(s, r, p, f"base64 {dt}"):
            v = np.frombuffer(base64.b64decode(r["data"][0]["embedding"]), dtype=npdt)
            if not close(v.astype(np.float64), ref[0], 2e-3):
                p.append(f"base64 {dt} differs")
    report("embed/base64", p)

    p = []
    for dim in (32, 128):
        s, r = embed(TEXTS, dimensions=dim)
        if not ok(s, r, p, f"dimensions={dim}"):
            continue
        for i, v in enumerate(vecs(r)):
            if len(v) != dim:
                p.append(f"dim {dim}: len {len(v)}")
                continue
            exp = np.asarray(ref[i][:dim])
            exp = exp / np.linalg.norm(exp)
            if cos(v, exp) < 0.9999 or abs(np.linalg.norm(v) - 1) > 1e-3:
                p.append(f"dim {dim} [{i}] cos to truncated+renorm={cos(v, exp):.6f} norm={np.linalg.norm(v):.4f}")
    report("embed/dimensions", p)

    p = []
    s, r = embed(TEXTS[1], use_activation=False)
    if ok(s, r, p, "use_activation=false"):
        v = vecs(r)[0]
        if abs(np.linalg.norm(v) - 1) < 1e-4:
            p.append("use_activation=false still normalized")
        if cos(v, ref[1]) < 0.9999:
            p.append(f"raw direction differs cos={cos(v, ref[1]):.6f}")
    report("embed/use_activation", p)

    p = []
    s, r = post("/pooling", {"model": model_name(), "input": TEXTS, "task": "embed"})
    if ok(s, r, p, "/pooling embed"):
        got = [d["data"] for d in sorted(r["data"], key=lambda d: d["index"])]
        for i, (a, b) in enumerate(zip(got, ref)):
            if cos(a, b) < 0.9999:
                p.append(f"[{i}] /pooling vs /v1/embeddings cos={cos(a, b):.6f}")
        if r["usage"]["prompt_tokens"] != batch["usage"]["prompt_tokens"]:
            p.append(f"/pooling usage {r['usage']} vs {batch['usage']}")
    report("embed/pooling-endpoint", p)

    p = []
    s, r = post("/v2/embed", {"model": model_name(), "texts": TEXTS, "embedding_types": ["float"]})
    if ok(s, r, p, "/v2/embed"):
        got = r["embeddings"]["float"]
        for i, (a, b) in enumerate(zip(got, ref)):
            if cos(a, b) < 0.9999:
                p.append(f"[{i}] cohere vs openai cos={cos(a, b):.6f}")
        billed = ((r.get("meta") or {}).get("billed_units") or {}).get("input_tokens")
        if billed != batch["usage"]["prompt_tokens"]:
            p.append(f"cohere billed input_tokens={billed} openai usage={batch['usage']['prompt_tokens']}")
    s, r = post("/v2/embed", {"model": model_name(), "texts": TEXTS, "embedding_types": ["float"],
                              "output_dimension": 64})
    if ok(s, r, p, "/v2/embed output_dimension"):
        s2, r2 = embed(TEXTS, dimensions=64)
        if ok(s2, r2, p, "dimensions=64"):
            for i, (a, b) in enumerate(zip(r["embeddings"]["float"], vecs(r2))):
                if len(a) != 64 or cos(a, b) < 0.9999:
                    p.append(f"[{i}] cohere output_dimension len={len(a)} cos={cos(a, b) if len(a) == len(b) else None}")
    s, r = post("/v2/embed", {"model": model_name(), "texts": TEXTS[:1],
                              "embedding_types": ["float", "binary", "ubinary", "int8", "uint8", "base64"]})
    if ok(s, r, p, "/v2/embed multi types"):
        e = r["embeddings"]
        f = np.asarray(e.get("float")[0]) if e.get("float") else None
        if f is not None:
            if e.get("base64"):
                v = np.frombuffer(base64.b64decode(e["base64"][0]), dtype="<f4")
                if not close(v, f, 1e-5):
                    p.append(f"cohere base64 != float (len {len(v)} vs {len(f)})")
            if e.get("ubinary"):
                bits = np.unpackbits(np.asarray(e["ubinary"][0], dtype=np.uint8))[:len(f)]
                exp = (f > 0).astype(np.uint8)
                if bits.tolist() != exp.tolist():
                    p.append(f"ubinary != sign bits of float ({int((bits != exp).sum())} differ)")
            if e.get("binary"):
                ub = np.asarray(e["binary"][0], dtype=np.int16) + 128
                if e.get("ubinary") and ub.tolist() != list(e["ubinary"][0]):
                    p.append("binary != ubinary - 128")
            if e.get("int8") and len(e["int8"][0]) != len(f):
                p.append(f"int8 len {len(e['int8'][0])} != {len(f)}")
            if e.get("uint8") and len(e["uint8"][0]) != len(f):
                p.append(f"uint8 len {len(e['uint8'][0])} != {len(f)}")
        print(f"   (info) cohere types returned: {sorted(k for k, v in e.items() if v)}")
    report("embed/cohere", p)

    p = []
    long_text = " ".join(["token"] * 60)
    s, tok = post("/tokenize", {"model": model_name(), "prompt": long_text})
    for n in (5, 17):
        s, r = embed(long_text, truncate_prompt_tokens=n)
        if not ok(s, r, p, f"truncate {n}"):
            continue
        if r["usage"]["prompt_tokens"] != n:
            p.append(f"truncate_prompt_tokens={n} usage={r['usage']['prompt_tokens']}")
        if isinstance(tok, dict) and tok.get("tokens"):
            for side, ids in (("right", tok["tokens"][:n]), ("left", tok["tokens"][-n:])):
                s2, r2 = embed(ids)
                if s2 == 200:
                    print(f"   (info) truncate {n}: cos to {side}-truncated ids = {cos(vecs(r)[0], vecs(r2)[0]):.6f}")
    s, r = embed(long_text, truncate_prompt_tokens=8, truncation_side="left")
    if ok(s, r, p, "truncation_side=left") and isinstance(tok, dict):
        s2, r2 = embed(tok["tokens"][-8:])
        if s2 == 200 and cos(vecs(r)[0], vecs(r2)[0]) < 0.9999:
            p.append(f"truncation_side=left cos to last-8 ids={cos(vecs(r)[0], vecs(r2)[0]):.6f}")
    s, r = embed([long_text, TEXTS[0]], truncate_prompt_tokens=8)
    if ok(s, r, p, "batch truncate"):
        s1, r1 = embed(TEXTS[0], truncate_prompt_tokens=8)
        if s1 == 200 and cos(vecs(r)[1], vecs(r1)[0]) < 0.9999:
            p.append("batch truncate differs from single truncate")
    report("embed/truncate", p)

    p = []
    msgs = [{"role": "user", "content": "What is the capital of France?"}]
    s, r = post("/v1/embeddings", {"model": model_name(), "messages": msgs})
    s2, tok = post("/tokenize", {"model": model_name(), "messages": msgs})
    if ok(s, r, p, "chat embed") and ok(s2, tok, p, "chat tokenize"):
        if r["usage"]["prompt_tokens"] != tok["count"]:
            p.append(f"chat embed usage={r['usage']['prompt_tokens']} tokenize={tok['count']}")
        s3, r3 = embed(tok["tokens"])
        if s3 == 200 and cos(vecs(r)[0], vecs(r3)[0]) < 0.9999:
            p.append(f"chat embed vs rendered ids cos={cos(vecs(r)[0], vecs(r3)[0]):.6f}")
    report("embed/chat", p)

    p = []
    s, r = embed(" ".join(["word"] * 5000))
    if s == 200:
        p.append(f"over-long input accepted: usage={r['usage']}")
    elif s >= 500:
        p.append(f"over-long input -> {s}: {str(r)[:200]}")
    s, r = embed("")
    if s >= 500:
        p.append(f"empty input -> {s}: {str(r)[:200]}")
    s, r = embed([])
    if s >= 500:
        p.append(f"empty list -> {s}: {str(r)[:200]}")
    s, r = embed(TEXTS[0], dimensions=100000)
    if s == 200 or s >= 500:
        p.append(f"dimensions too large -> {s}: {str(r)[:200]}")
    report("embed/errors", p)


# ------------------------------------------------------------- rerank
QUERY = "What is the capital of France?"
DOCS = ["Paris is the capital and largest city of France.",
        "The Eiffel Tower is in Paris.",
        "Berlin is the capital of Germany.",
        "Bananas are rich in potassium."]


def rerank_checks():
    p = []
    s, rr = post("/rerank", {"model": model_name(), "query": QUERY, "documents": DOCS})
    if not ok(s, rr, p, "/rerank"):
        report("rerank/basic", p)
        return
    scores = {x["index"]: x["relevance_score"] for x in rr["results"]}
    order = [x["index"] for x in rr["results"]]
    if sorted(scores) != list(range(len(DOCS))):
        p.append(f"indices {sorted(scores)}")
    if [scores[i] for i in order] != sorted(scores.values(), reverse=True):
        p.append("results not sorted by relevance")
    for x in rr["results"]:
        doc = (x.get("document") or {}).get("text")
        if doc != DOCS[x["index"]]:
            p.append(f"document text mismatch at {x['index']}: {doc!r}")
    report("rerank/basic", p)

    p = []
    s, sc = post("/score", {"model": model_name(), "queries": QUERY, "documents": DOCS})
    if ok(s, sc, p, "/score"):
        for d in sc["data"]:
            if abs(d["score"] - scores[d["index"]]) > 1e-4:
                p.append(f"score[{d['index']}]={d['score']:.6f} rerank={scores[d['index']]:.6f}")
        if sc["usage"]["prompt_tokens"] != rr["usage"]["prompt_tokens"]:
            p.append(f"usage score={sc['usage']} rerank={rr['usage']}")
    for path, body in (("/v1/score", {"queries": QUERY, "documents": DOCS}),
                       ("/score", {"text_1": QUERY, "text_2": DOCS}),
                       ("/score", {"data_1": QUERY, "data_2": DOCS}),
                       ("/score", {"queries": [QUERY] * len(DOCS), "documents": DOCS}),
                       ("/score", {"queries": QUERY, "items": DOCS})):
        s, r = post(path, {"model": model_name(), **body})
        if ok(s, r, p, f"{path} {list(body)}"):
            for d in r["data"]:
                if abs(d["score"] - scores[d["index"]]) > 1e-4:
                    p.append(f"{path} {list(body)}[{d['index']}]={d['score']:.6f} vs {scores[d['index']]:.6f}")
    report("rerank/score-forms", p)

    p = []
    for path in ("/v1/rerank", "/v2/rerank"):
        s, r = post(path, {"model": model_name(), "query": QUERY, "documents": DOCS})
        if ok(s, r, p, path):
            for x in r["results"]:
                if abs(x["relevance_score"] - scores[x["index"]]) > 1e-4:
                    p.append(f"{path}[{x['index']}] {x['relevance_score']:.6f} vs {scores[x['index']]:.6f}")
    for top_n in (1, 2, 10):
        s, r = post("/rerank", {"model": model_name(), "query": QUERY, "documents": DOCS, "top_n": top_n})
        if ok(s, r, p, f"top_n={top_n}"):
            want = order[:min(top_n, len(DOCS))]
            got = [x["index"] for x in r["results"]]
            if got != want:
                p.append(f"top_n={top_n} got {got} want {want}")
            if r["usage"]["prompt_tokens"] != rr["usage"]["prompt_tokens"]:
                p.append(f"top_n={top_n} usage {r['usage']} vs {rr['usage']}")
    s, r = post("/rerank", {"model": model_name(), "query": QUERY, "documents": DOCS, "return_documents": False})
    if ok(s, r, p, "return_documents=false") and any(x.get("document") for x in r["results"]):
        p.append("documents returned although return_documents=false")
    report("rerank/variants", p)

    p = []
    for i, d in enumerate(DOCS):
        s, r = post("/score", {"model": model_name(), "queries": QUERY, "documents": d})
        if ok(s, r, p, f"single {i}") and abs(r["data"][0]["score"] - scores[i]) > 1e-4:
            p.append(f"single doc {i}: {r['data'][0]['score']:.6f} vs batch {scores[i]:.6f}")
    report("rerank/single-vs-batch", p)

    p = []
    long_doc = DOCS[0] + " " + " ".join(["filler"] * 200)
    s, full = post("/score", {"model": model_name(), "queries": QUERY, "documents": [long_doc, DOCS[0]]})
    s2, trunc = post("/score", {"model": model_name(), "queries": QUERY, "documents": [long_doc, DOCS[0]],
                                "max_tokens_per_doc": 12})
    s3, rtrunc = post("/rerank", {"model": model_name(), "query": QUERY, "documents": [long_doc, DOCS[0]],
                                  "max_tokens_per_doc": 12})
    if ok(s, full, p, "long") and ok(s2, trunc, p, "max_tokens_per_doc") and ok(s3, rtrunc, p, "rerank max_tokens_per_doc"):
        if trunc["usage"]["prompt_tokens"] >= full["usage"]["prompt_tokens"]:
            p.append(f"max_tokens_per_doc did not reduce usage: {trunc['usage']} vs {full['usage']}")
        rs = {x["index"]: x["relevance_score"] for x in rtrunc["results"]}
        for d in trunc["data"]:
            if abs(d["score"] - rs[d["index"]]) > 1e-4:
                p.append(f"score vs rerank with max_tokens_per_doc [{d['index']}] {d['score']:.6f} vs {rs[d['index']]:.6f}")
        if trunc["usage"]["prompt_tokens"] != rtrunc["usage"]["prompt_tokens"]:
            p.append(f"usage score={trunc['usage']} rerank={rtrunc['usage']}")
    s, r = post("/score", {"model": model_name(), "queries": QUERY + " " + " ".join(["q"] * 100), "documents": DOCS[:2],
                           "max_tokens_per_query": 6})
    if s >= 500:
        p.append(f"max_tokens_per_query -> {s}: {str(r)[:200]}")
    s, r = post("/score", {"model": model_name(), "queries": QUERY, "documents": DOCS, "truncate_prompt_tokens": 10})
    if s == 200:
        if r["usage"]["prompt_tokens"] != 10 * len(DOCS):
            p.append(f"truncate_prompt_tokens=10 usage={r['usage']}")
    elif s >= 500:
        p.append(f"truncate_prompt_tokens -> {s}")
    report("rerank/truncation", p)

    p = []
    s, cl = post("/classify", {"model": model_name(), "input": [QUERY]})
    if s >= 500:
        p.append(f"/classify -> {s}: {str(cl)[:200]}")
    s, r = post("/score", {"model": model_name(), "queries": QUERY, "documents": DOCS, "use_activation": False})
    if ok(s, r, p, "use_activation=false"):
        for d in r["data"]:
            sig = 1 / (1 + math.exp(-d["score"]))
            if abs(sig - scores[d["index"]]) > 1e-4:
                p.append(f"sigmoid(raw[{d['index']}])={sig:.6f} vs {scores[d['index']]:.6f}")
    s, r = post("/rerank", {"model": model_name(), "query": QUERY, "documents": []})
    if s >= 500:
        p.append(f"empty documents -> {s}")
    report("rerank/misc", p)


# ------------------------------------------------------------- classify
CLS_TEXTS = ["I love this movie, it is wonderful!", "This was a terrible waste of time.", "It is okay."]


def classify_checks():
    p = []
    s, b = post("/classify", {"model": model_name(), "input": CLS_TEXTS})
    if not ok(s, b, p, "batch"):
        report("classify/batch", p)
        return
    data = sorted(b["data"], key=lambda d: d["index"])
    for d in data:
        if abs(sum(d["probs"]) - 1) > 1e-3:
            p.append(f"[{d['index']}] probs sum {sum(d['probs'])}")
        if len(d["probs"]) != d["num_classes"]:
            p.append(f"[{d['index']}] num_classes {d['num_classes']} != {len(d['probs'])}")
    tok_sum = 0
    for i, t in enumerate(CLS_TEXTS):
        s1, r1 = post("/classify", {"model": model_name(), "input": t})
        if ok(s1, r1, p, "single"):
            tok_sum += r1["usage"]["prompt_tokens"]
            if not close(r1["data"][0]["probs"], data[i]["probs"], 1e-4):
                p.append(f"[{i}] single vs batch probs")
            if r1["data"][0]["label"] != data[i]["label"]:
                p.append(f"[{i}] label single={r1['data'][0]['label']} batch={data[i]['label']}")
    if tok_sum != b["usage"]["prompt_tokens"]:
        p.append(f"usage batch={b['usage']} sum={tok_sum}")
    report("classify/batch-vs-single", p)

    p = []
    s, r = post("/pooling", {"model": model_name(), "input": CLS_TEXTS, "task": "classify"})
    if ok(s, r, p, "/pooling classify"):
        for d in sorted(r["data"], key=lambda d: d["index"]):
            if not close(d["data"], data[d["index"]]["probs"], 1e-4):
                p.append(f"/pooling[{d['index']}] {d['data']} vs {data[d['index']]['probs']}")
    s, r = post("/classify", {"model": model_name(), "input": CLS_TEXTS, "use_activation": False})
    if ok(s, r, p, "use_activation=false"):
        for d in sorted(r["data"], key=lambda d: d["index"]):
            logits = np.asarray(d["probs"], dtype=np.float64)
            sm = np.exp(logits - logits.max())
            sm /= sm.sum()
            if not close(sm, data[d["index"]]["probs"], 1e-4):
                p.append(f"softmax(raw[{d['index']}]) != probs")
    s, tok = post("/tokenize", {"model": model_name(), "prompt": CLS_TEXTS[0]})
    if ok(s, tok, p, "tokenize"):
        s, r = post("/classify", {"model": model_name(), "input": tok["tokens"]})
        if ok(s, r, p, "ids input") and not close(r["data"][0]["probs"], data[0]["probs"], 1e-4):
            p.append("token-id input differs")
        s, r = post("/classify", {"model": model_name(), "input": CLS_TEXTS[0]})
        if s == 200 and r["usage"]["prompt_tokens"] != tok["count"]:
            p.append(f"usage {r['usage']['prompt_tokens']} vs tokenize {tok['count']}")
    report("classify/variants", p)


# ------------------------------------------------------------- asr
def asr_checks():
    from vllm.assets.audio import AudioAsset

    path = AudioAsset("mary_had_lamb").get_local_path()
    audio = open(path, "rb").read()

    def call(endpoint, **fields):
        files = {"file": ("audio.ogg", audio, "audio/ogg")}
        data = {"model": model_name(), "temperature": "0", **{k: str(v) for k, v in fields.items()
                                                                 if not isinstance(v, list)}}
        for k, v in fields.items():
            if isinstance(v, list):
                data[k] = v
        return client.post(endpoint, files=files, data=data)

    for endpoint in ("/v1/audio/transcriptions", "/v1/audio/translations"):
        tag = endpoint.rsplit("/", 1)[-1]
        p = []
        r = call(endpoint, language="en", response_format="json")
        if r.status_code != 200:
            report(f"asr/{tag}", [f"json status {r.status_code} {r.text[:300]}"])
            continue
        j = r.json()
        text = j["text"]
        print(f"   (info) {tag} json: {text!r} usage={j.get('usage')}")
        r = call(endpoint, language="en", response_format="text")
        if r.status_code != 200:
            p.append(f"text status {r.status_code}")
        elif r.text.strip().strip('"') != text.strip():
            p.append(f"text format {r.text.strip()!r} != json {text.strip()!r}")
        r = call(endpoint, language="en", response_format="verbose_json")
        if r.status_code != 200:
            p.append(f"verbose_json status {r.status_code} {r.text[:200]}")
        else:
            v = r.json()
            seg_text = "".join(s["text"] for s in v.get("segments") or [])
            if v.get("text", "").strip() != text.strip():
                p.append(f"verbose_json text {v.get('text')!r} != json {text!r}")
            if seg_text.strip() != text.strip():
                p.append(f"segments joined {seg_text!r} != text {text!r}")
            if v.get("duration") is None:
                p.append("verbose_json has no duration")
            segs = v.get("segments") or []
            if any(s["end"] < s["start"] for s in segs) or any(
                    segs[i + 1]["start"] < segs[i]["start"] for i in range(len(segs) - 1)):
                p.append(f"segment times not ordered: {[(s['start'], s['end']) for s in segs]}")
        for fmt in ("srt", "vtt"):
            r = call(endpoint, language="en", response_format=fmt)
            if r.status_code != 200:
                p.append(f"{fmt} status {r.status_code} {r.text[:200]}")
            else:
                words = [w for w in text.lower().replace(",", " ").replace(".", " ").split() if w]
                if words and words[0] not in r.text.lower():
                    p.append(f"{fmt} lacks transcript words: {r.text[:200]!r}")
        with client.stream("POST", endpoint, files={"file": ("audio.ogg", audio, "audio/ogg")},
                           data={"model": model_name(), "temperature": "0", "language": "en", "stream": "true",
                                 "stream_include_usage": "true"}) as sr:
            deltas, usage, n_finish = "", None, 0
            if sr.status_code != 200:
                sr.read()
                p.append(f"stream status {sr.status_code} {sr.text[:200]}")
            else:
                for line in sr.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    ev = json.loads(payload)
                    if ev.get("usage"):
                        usage = ev["usage"]
                    for ch in ev.get("choices") or []:
                        deltas += (ch.get("delta") or {}).get("content") or ""
                        if ch.get("finish_reason"):
                            n_finish += 1
                if deltas.strip() != text.strip():
                    p.append(f"stream deltas {deltas!r} != json {text!r}")
                if n_finish != 1:
                    p.append(f"stream finish_reason count {n_finish}")
                if j.get("usage") and usage and j["usage"] != usage:
                    print(f"   (info) {tag} usage json={j['usage']} stream={usage}")
        report(f"asr/{tag}", p)


SUITES = {"embed": embed_checks, "rerank": rerank_checks, "classify": classify_checks, "asr": asr_checks}
print(f"===== {SUITE} ({model_name()})", flush=True)
try:
    SUITES[SUITE]()
except Exception:
    traceback.print_exc()
    FAILS.append(f"{SUITE}: exception {traceback.format_exc()[-400:]}")
print(f"\n{len(FAILS)} failure(s) in {SUITE}")
for f in FAILS:
    print(" -", f[:700])
