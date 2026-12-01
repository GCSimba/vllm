"""Differential and invariant checks against a running vLLM server.

Each check sends equivalent requests that must agree (stream vs non-stream,
/tokenize vs usage, count_tokens vs usage) and validates streaming protocol
invariants (event order, item ids, finish reasons). Mismatches are reported,
nothing is fixed here.

Usage: python diffcheck.py http://127.0.0.1:8000 [suite ...]
"""

import json
import os
import re
import sys
import traceback
from collections import defaultdict

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
ONLY = set(sys.argv[2:])
client = httpx.Client(base_url=BASE, timeout=1200)
FAILS: list[str] = []
_MODEL = None
SKIP = re.compile(os.environ["DIFFCHECK_SKIP"]) if os.environ.get("DIFFCHECK_SKIP") else None
RECORD_PATH = os.environ.get("DIFFCHECK_RECORD")
RECORD: dict[str, dict] = {}
_CURRENT_TEST = ["?"]


def model_name():
    global _MODEL
    if _MODEL is None:
        _MODEL = client.get("/v1/models").json()["data"][0]["id"]
    return _MODEL


def post(path, body):
    r = client.post(path, json=body)
    try:
        status, data = r.status_code, r.json()
    except Exception:
        status, data = r.status_code, r.text
    if RECORD_PATH:
        key = f"{_CURRENT_TEST[0]} {path} {json.dumps(body, sort_keys=True)}"
        RECORD[key] = {"status": status, "body": data}
    return status, data


def sse(path, body):
    events = []
    with client.stream("POST", path, json=body) as r:
        status = r.status_code
        if status != 200:
            r.read()
            return status, [(None, {"_error": r.text[:500]})]
        event_name = None
        for line in r.iter_lines():
            if not line:
                continue
            if line.startswith("event:"):
                event_name = line[6:].strip()
                continue
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                events.append(("[DONE]", {}))
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                obj = {"_raw": payload}
            events.append((event_name, obj))
    return status, events


def begin(name):
    """Mark the start of a test; return False if DIFFCHECK_SKIP matches it."""
    _CURRENT_TEST[0] = name
    if SKIP is not None and SKIP.search(name):
        print(f"[SKIP] {name}", flush=True)
        return False
    return True


def report(name, problems):
    ok = not problems
    detail = "; ".join(problems)
    print(f"[{'OK  ' if ok else 'FAIL'}] {name} {detail[:2500]}", flush=True)
    if not ok:
        FAILS.append(f"{name}: {detail[:600]}")


def norm_args(a):
    if isinstance(a, (dict, list)):
        return a
    try:
        return json.loads(a)
    except Exception:
        return a


NOTHINK = {"chat_template_kwargs": {"enable_thinking": False}}

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather in a city",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}
TIME_TOOL = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "Get the current local time in a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
TOOLS = [WEATHER_TOOL, TIME_TOOL]
TWO_CITY = [{"role": "user", "content": "What's the weather like in Paris and in Tokyo right now?"}]
CAPITAL = [{"role": "user", "content": "What is the capital of France? Answer in one word."}]
COUNT = [{"role": "user", "content": "Count from 1 to 20, comma separated."}]


# ---------------------------------------------------------------- chat
def accumulate_chat(events, problems):
    acc = {}
    usage = None
    usage_seen = False
    last_chunk_usage = {}
    for name, ev in events:
        if name == "[DONE]":
            continue
        if "choices" not in ev:
            problems.append(f"chunk without choices: {str(ev)[:200]}")
            continue
        if not ev["choices"]:
            if ev.get("usage"):
                usage = ev["usage"]
                usage_seen = True
            continue
        if usage_seen:
            problems.append("choice chunk after the usage chunk")
        for ch in ev["choices"]:
            i = ch["index"]
            d = ch.get("delta") or {}
            st = acc.get(i)
            if st is None:
                st = acc[i] = {"content": "", "reasoning": "", "tool_calls": {}, "finish_reason": None,
                               "stop_reason": None, "logprobs": [], "token_ids": [], "n_finish": 0}
                if d.get("role") != "assistant":
                    problems.append(f"[{i}] first chunk has no assistant role: {str(d)[:120]}")
            elif st["n_finish"]:
                problems.append(f"[{i}] chunk after finish_reason: {str(ch)[:160]}")
            if d.get("content"):
                st["content"] += d["content"]
            if d.get("reasoning"):
                st["reasoning"] += d["reasoning"]
            for tc in d.get("tool_calls") or []:
                fn = tc.get("function") or {}
                t = st["tool_calls"].get(tc["index"])
                if t is None:
                    t = st["tool_calls"][tc["index"]] = {"name": "", "arguments": "", "id": tc.get("id")}
                    if not tc.get("id") or not fn.get("name"):
                        problems.append(f"[{i}] first delta of tool {tc['index']} lacks id/name: {str(tc)[:160]}")
                else:
                    if tc.get("id") and tc["id"] != t["id"]:
                        problems.append(f"[{i}] tool {tc['index']} id changed {t['id']} -> {tc['id']}")
                    if fn.get("name"):
                        problems.append(f"[{i}] tool {tc['index']} name repeated in a later delta: {fn['name']!r}")
                if fn.get("name"):
                    t["name"] += fn["name"]
                if fn.get("arguments"):
                    t["arguments"] += fn["arguments"]
            if ch.get("finish_reason"):
                st["n_finish"] += 1
                st["finish_reason"] = ch["finish_reason"]
                st["stop_reason"] = ch.get("stop_reason")
            if ch.get("logprobs") and ch["logprobs"].get("content"):
                st["logprobs"] += [c["token"] for c in ch["logprobs"]["content"]]
            if ch.get("token_ids"):
                st["token_ids"] += ch["token_ids"]
            if ev.get("usage"):
                last_chunk_usage[i] = ev["usage"]
    for i, st in acc.items():
        if st["n_finish"] != 1:
            problems.append(f"[{i}] finish_reason sent {st['n_finish']} times")
    return acc, usage, last_chunk_usage


def compare_chat(name, body, stream_extra=None):
    if not begin(name):
        return None
    body = {"model": model_name(), "temperature": 0, **body}
    problems = []
    s1, full = post("/v1/chat/completions", body)
    if s1 != 200:
        report(name, [f"non-stream status {s1}: {str(full)[:400]}"])
        return None
    sbody = {**body, "stream": True, "stream_options": {"include_usage": True}, **(stream_extra or {})}
    s2, events = sse("/v1/chat/completions", sbody)
    if s2 != 200:
        report(name, [f"stream status {s2}: {str(events)[:400]}"])
        return full
    acc, usage, chunk_usage = accumulate_chat(events, problems)
    for ch in full["choices"]:
        i = ch["index"]
        st = acc.get(i)
        if st is None:
            problems.append(f"choice {i} missing in stream")
            continue
        msg = ch["message"]
        if (msg.get("content") or "") != st["content"]:
            problems.append(f"[{i}] content full={msg.get('content')!r} stream={st['content']!r}")
        if (msg.get("reasoning") or "") != st["reasoning"]:
            problems.append(f"[{i}] reasoning full={(msg.get('reasoning') or '')[-120:]!r} "
                            f"stream={st['reasoning'][-120:]!r}")
        ftc = [(t["function"]["name"], norm_args(t["function"]["arguments"])) for t in msg.get("tool_calls") or []]
        stc = [(t["name"], norm_args(t["arguments"])) for _, t in sorted(st["tool_calls"].items())]
        if ftc != stc:
            problems.append(f"[{i}] tool_calls full={ftc} stream={stc}")
        for t in msg.get("tool_calls") or []:
            if isinstance(norm_args(t["function"]["arguments"]), str):
                problems.append(f"[{i}] non-stream tool arguments are not JSON: {t['function']['arguments']!r}")
        if ch["finish_reason"] != st["finish_reason"]:
            problems.append(f"[{i}] finish_reason full={ch['finish_reason']} stream={st['finish_reason']}")
        if ch.get("stop_reason") != st["stop_reason"]:
            problems.append(f"[{i}] stop_reason full={ch.get('stop_reason')!r} stream={st['stop_reason']!r}")
        if body.get("logprobs"):
            flp = [c["token"] for c in (ch.get("logprobs") or {}).get("content") or []]
            if flp != st["logprobs"]:
                problems.append(f"[{i}] logprob tokens full={len(flp)} {flp[:6]} stream={len(st['logprobs'])} "
                                f"{st['logprobs'][:6]}")
        if body.get("return_token_ids") and (ch.get("token_ids") or []) != st["token_ids"]:
            problems.append(f"[{i}] token_ids full={len(ch.get('token_ids') or [])} stream={len(st['token_ids'])}")
    if len(acc) != len(full["choices"]):
        problems.append(f"choice count full={len(full['choices'])} stream={len(acc)}")
    fu = full.get("usage") or {}
    if usage is None:
        problems.append("no usage chunk in stream")
    else:
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if fu.get(k) != usage.get(k):
                problems.append(f"usage.{k} full={fu.get(k)} stream={usage.get(k)}")
        fd = (fu.get("completion_tokens_details") or {}).get("reasoning_tokens")
        sd = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        if fd != sd:
            problems.append(f"reasoning_tokens full={fd} stream={sd}")
    if stream_extra and stream_extra.get("stream_options", {}).get("continuous_usage_stats") and len(acc) == 1:
        last = chunk_usage.get(0)
        if last is None or usage is None or last.get("completion_tokens") != usage.get("completion_tokens"):
            problems.append(f"continuous usage last chunk {last} != final {usage}")
    report(name, problems)
    return full


def chat_checks():
    compare_chat("chat/plain-thinking", {"messages": CAPITAL, "max_tokens": 300})
    compare_chat("chat/plain-nothink", {"messages": CAPITAL, "max_tokens": 60, **NOTHINK})
    compare_chat("chat/length-in-reasoning", {"messages": CAPITAL, "max_tokens": 12})
    compare_chat("chat/max_completion_tokens", {"messages": CAPITAL, "max_completion_tokens": 20, **NOTHINK})
    compare_chat("chat/logprobs-nothink", {"messages": CAPITAL, "max_tokens": 40, "logprobs": True,
                                            "top_logprobs": 2, **NOTHINK})
    compare_chat("chat/logprobs-thinking", {"messages": CAPITAL, "max_tokens": 80, "logprobs": True,
                                             "top_logprobs": 2})
    compare_chat("chat/token_ids", {"messages": CAPITAL, "max_tokens": 60, "return_token_ids": True})
    compare_chat("chat/stop-string", {"messages": COUNT, "max_tokens": 80, "stop": ["7"], **NOTHINK})
    compare_chat("chat/stop-string-include", {"messages": COUNT, "max_tokens": 80, "stop": ["7"],
                                               "include_stop_str_in_output": True, **NOTHINK})
    compare_chat("chat/stop-in-reasoning", {"messages": COUNT, "max_tokens": 200, "stop": ["count"]})
    compare_chat("chat/stop_token_ids", {"messages": COUNT, "max_tokens": 80, "stop_token_ids": [220, 16],
                                          **NOTHINK})
    compare_chat("chat/n2-seed", {"messages": CAPITAL, "max_tokens": 30, "n": 2, "temperature": 0.8,
                                   "seed": 7, **NOTHINK})
    compare_chat("chat/continuous-usage", {"messages": CAPITAL, "max_tokens": 40, **NOTHINK},
                 stream_extra={"stream_options": {"include_usage": True, "continuous_usage_stats": True}})
    compare_chat("chat/continuous-usage-thinking", {"messages": CAPITAL, "max_tokens": 60},
                 stream_extra={"stream_options": {"include_usage": True, "continuous_usage_stats": True}})
    compare_chat("chat/tools-auto", {"messages": TWO_CITY, "tools": TOOLS, "max_tokens": 500})
    compare_chat("chat/tools-auto-nothink", {"messages": TWO_CITY, "tools": TOOLS, "max_tokens": 200, **NOTHINK})
    compare_chat("chat/tools-n2", {"messages": TWO_CITY, "tools": TOOLS, "max_tokens": 200, "n": 2,
                                    "temperature": 0.7, "seed": 11, **NOTHINK})
    compare_chat("chat/tools-parallel-false", {"messages": TWO_CITY, "tools": TOOLS, "max_tokens": 200,
                                                "parallel_tool_calls": False, **NOTHINK})
    compare_chat("chat/tools-required", {"messages": TWO_CITY, "tools": TOOLS, "max_tokens": 200,
                                          "tool_choice": "required", **NOTHINK})
    compare_chat("chat/tools-named", {"messages": TWO_CITY, "tools": TOOLS, "max_tokens": 200,
                                       "tool_choice": {"type": "function", "function": {"name": "get_time"}},
                                       **NOTHINK})
    compare_chat("chat/tools-none", {"messages": TWO_CITY, "tools": TOOLS, "max_tokens": 120,
                                      "tool_choice": "none", **NOTHINK})
    compare_chat("chat/tools-length-cut", {"messages": TWO_CITY, "tools": TOOLS, "max_tokens": 25, **NOTHINK})
    compare_chat("chat/tools-logprobs", {"messages": TWO_CITY, "tools": TOOLS, "max_tokens": 200, "logprobs": True,
                                          **NOTHINK})
    compare_chat("chat/tools-stop", {"messages": TWO_CITY, "tools": TOOLS, "max_tokens": 200, "stop": ["Tokyo"],
                                      **NOTHINK})
    compare_chat("chat/tool-result-turn", {"messages": TWO_CITY + [
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "get_weather",
                                                               "arguments": "{\"city\": \"Paris\"}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 21 C"}],
        "tools": TOOLS, "max_tokens": 200, **NOTHINK})
    compare_chat("chat/json-schema", {"messages": [{"role": "user", "content": "Give me a person named Ann aged 31 as JSON."}],
                                       "max_tokens": 300, "response_format": {"type": "json_schema", "json_schema": {
                                           "name": "person", "schema": {"type": "object", "properties": {
                                               "name": {"type": "string"}, "age": {"type": "integer"}},
                                               "required": ["name", "age"]}}}})
    compare_chat("chat/json-object-nothink", {"messages": [{"role": "user", "content": "Return a JSON object with key a=1."}],
                                               "max_tokens": 60, "response_format": {"type": "json_object"}, **NOTHINK})
    compare_chat("chat/echo", {"messages": [{"role": "user", "content": "Hi"},
                                             {"role": "assistant", "content": "The capital of France is"}],
                                "add_generation_prompt": False, "continue_final_message": True, "echo": True,
                                "max_tokens": 10, **NOTHINK})
    compare_chat("chat/continue-final-thinking", {"messages": [{"role": "user", "content": "Capital of France?"},
                                                               {"role": "assistant", "content": "<think>\nThe user asks"}],
                                                  "add_generation_prompt": False, "continue_final_message": True,
                                                  "max_tokens": 60})
    compare_chat("chat/include_reasoning-false", {"messages": CAPITAL, "max_tokens": 120,
                                                  "include_reasoning": False})
    compare_chat("chat/min_tokens", {"messages": CAPITAL, "max_tokens": 30, "min_tokens": 20, **NOTHINK})
    compare_chat("chat/logit_bias", {"messages": CAPITAL, "max_tokens": 20, "logit_bias": {"59604": -100}, **NOTHINK})
    # beam search: non-stream only (usage vs outputs)
    if not begin("chat/beam-search"):
        return
    s, full = post("/v1/chat/completions", {"model": model_name(), "messages": CAPITAL, "max_tokens": 16,
                                            "n": 2, "use_beam_search": True, "temperature": 0, **NOTHINK})
    if s != 200:
        report("chat/beam-search", [f"status {s}: {str(full)[:300]}"])
    else:
        problems = []
        if len(full["choices"]) != 2:
            problems.append(f"{len(full['choices'])} choices")
        report("chat/beam-search", problems)
    s, events = sse("/v1/chat/completions", {"model": model_name(), "messages": CAPITAL, "max_tokens": 16, "n": 2,
                                             "use_beam_search": True, "temperature": 0, "stream": True,
                                             "stream_options": {"include_usage": True}, **NOTHINK})
    if s == 200 and full and isinstance(full, dict) and full.get("choices"):
        problems = []
        acc, usage, _ = accumulate_chat(events, problems)
        fc = sorted((c["message"]["content"] or "") for c in full["choices"])
        sc = sorted(st["content"] for st in acc.values())
        if fc != sc:
            problems.append(f"beam contents full={fc} stream={sc}")
        if usage and usage.get("completion_tokens") != full["usage"]["completion_tokens"]:
            problems.append(f"beam usage full={full['usage']} stream={usage}")
        report("chat/beam-search-stream", problems)
    else:
        report("chat/beam-search-stream", [f"stream status {s}: {str(events)[:300]}"])


def tokenize_checks():
    variants = {
        "plain": {"messages": [{"role": "user", "content": "Hello there"}]},
        "tools": {"messages": [{"role": "user", "content": "Weather in Paris?"}], "tools": [WEATHER_TOOL]},
        "nothink": {"messages": [{"role": "user", "content": "Hello there"}], **NOTHINK},
        "system": {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hello"}]},
        "tool-turn": {"messages": TWO_CITY + [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"}], "tools": TOOLS},
        "continue": {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
                     "add_generation_prompt": False, "continue_final_message": True},
    }
    for name, v in variants.items():
        if not begin(f"tokenize/{name}"):
            continue
        s, tok = post("/tokenize", {"model": model_name(), **v})
        s2, chat = post("/v1/chat/completions", {"model": model_name(), "max_tokens": 1, **v})
        if s != 200 or s2 != 200:
            report(f"tokenize/{name}", [f"status {s} {s2}: {str(tok)[:200]} {str(chat)[:200]}"])
            continue
        p = [] if tok["count"] == chat["usage"]["prompt_tokens"] else [
            f"tokenize={tok['count']} chat_prompt_tokens={chat['usage']['prompt_tokens']}"]
        report(f"tokenize/{name}", p)
    text = "Hello wörld 🤖 数学"
    s, tok = post("/tokenize", {"model": model_name(), "prompt": text})
    s2, det = post("/detokenize", {"model": model_name(), "tokens": tok.get("tokens", [])})
    report("tokenize/roundtrip", [] if s == 200 and s2 == 200 and det.get("prompt") == text else [f"{tok} {det}"])
    s, tok = post("/tokenize", {"model": model_name(), "prompt": text, "return_token_strs": True})
    p = []
    if s != 200:
        p.append(f"status {s} {tok}")
    elif len(tok.get("token_strs") or []) != len(tok.get("tokens") or []):
        p.append(f"token_strs {len(tok.get('token_strs') or [])} != tokens {len(tok['tokens'])}")
    report("tokenize/token_strs", p)


# --------------------------------------------------------- completions
def accumulate_cmpl(events, problems):
    acc = {}
    usage = None
    for name, ev in events:
        if name == "[DONE]":
            continue
        if ev.get("usage") and not ev.get("choices"):
            usage = ev["usage"]
        for ch in ev.get("choices") or []:
            st = acc.setdefault(ch["index"], {"text": "", "finish_reason": None, "tokens": [], "offsets": [],
                                              "token_logprobs": [], "stop_reason": None, "n_finish": 0,
                                              "prompt_logprobs": None, "prompt_token_ids": None})
            if st["n_finish"]:
                problems.append(f"[{ch['index']}] chunk after finish_reason")
            st["text"] += ch.get("text") or ""
            if ch.get("finish_reason"):
                st["n_finish"] += 1
                st["finish_reason"] = ch["finish_reason"]
                st["stop_reason"] = ch.get("stop_reason")
            lp = ch.get("logprobs")
            if lp:
                st["tokens"] += lp.get("tokens") or []
                st["offsets"] += lp.get("text_offset") or []
                st["token_logprobs"] += lp.get("token_logprobs") or []
            if ch.get("prompt_logprobs") is not None:
                st["prompt_logprobs"] = ch["prompt_logprobs"]
            if ch.get("prompt_token_ids") is not None:
                st["prompt_token_ids"] = ch["prompt_token_ids"]
    return acc, usage


def compare_cmpl(name, body):
    if not begin(name):
        return
    body = {"model": model_name(), "temperature": 0, **body}
    problems = []
    s1, full = post("/v1/completions", body)
    if s1 != 200:
        report(name, [f"non-stream status {s1}: {str(full)[:300]}"])
        return
    s2, events = sse("/v1/completions", {**body, "stream": True, "stream_options": {"include_usage": True}})
    if s2 != 200:
        report(name, [f"stream status {s2}: {str(events)[:300]}"])
        return
    acc, usage = accumulate_cmpl(events, problems)
    for ch in full["choices"]:
        i = ch["index"]
        st = acc.get(i, {})
        if ch["text"] != st.get("text"):
            problems.append(f"[{i}] text full={ch['text']!r} stream={st.get('text')!r}")
        if ch["finish_reason"] != st.get("finish_reason"):
            problems.append(f"[{i}] finish full={ch['finish_reason']} stream={st.get('finish_reason')}")
        if ch.get("stop_reason") != st.get("stop_reason"):
            problems.append(f"[{i}] stop_reason full={ch.get('stop_reason')!r} stream={st.get('stop_reason')!r}")
        if st.get("n_finish") != 1:
            problems.append(f"[{i}] finish_reason sent {st.get('n_finish')} times")
        lp = ch.get("logprobs")
        if lp:
            if lp["tokens"] != st.get("tokens"):
                problems.append(f"[{i}] tokens full={lp['tokens'][:8]} stream={st.get('tokens', [])[:8]}")
            if lp["text_offset"] != st.get("offsets"):
                problems.append(f"[{i}] text_offset full={lp['text_offset'][:12]} stream={st.get('offsets', [])[:12]}")
            exp, pos = [], (lp["text_offset"][0] if lp["text_offset"] else 0)
            for t in lp["tokens"]:
                exp.append(pos)
                pos += len(t)
            if exp != lp["text_offset"]:
                problems.append(f"[{i}] text_offset not cumulative: {lp['text_offset'][:12]} vs {exp[:12]}")
            if not body.get("echo") and "".join(lp["tokens"]) != ch["text"]:
                problems.append(f"[{i}] tokens join {''.join(lp['tokens'])!r} != text {ch['text']!r}")
            if len(lp["tokens"]) != len(lp["token_logprobs"]):
                problems.append(f"[{i}] tokens/token_logprobs length mismatch")
        if body.get("prompt_logprobs") is not None:
            fpl = ch.get("prompt_logprobs")
            spl = st.get("prompt_logprobs")
            if (fpl is None) != (spl is None) or (fpl and spl and len(fpl) != len(spl)):
                problems.append(f"[{i}] prompt_logprobs full={None if fpl is None else len(fpl)} "
                                f"stream={None if spl is None else len(spl)}")
    fu = full.get("usage") or {}
    if usage:
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if fu.get(k) != usage.get(k):
                problems.append(f"usage.{k} full={fu.get(k)} stream={usage.get(k)}")
    else:
        problems.append("no usage in stream")
    report(name, problems)


def completion_checks():
    p = "The capital of France is"
    compare_cmpl("cmpl/plain", {"prompt": p, "max_tokens": 16})
    compare_cmpl("cmpl/logprobs", {"prompt": p, "max_tokens": 16, "logprobs": 2})
    compare_cmpl("cmpl/echo-logprobs", {"prompt": p, "max_tokens": 8, "logprobs": 1, "echo": True})
    compare_cmpl("cmpl/echo-max0", {"prompt": p, "max_tokens": 0, "echo": True, "logprobs": 1})
    compare_cmpl("cmpl/stop", {"prompt": "1, 2, 3,", "max_tokens": 40, "stop": [" 7"]})
    compare_cmpl("cmpl/stop-include", {"prompt": "1, 2, 3,", "max_tokens": 40, "stop": [" 7"],
                                        "include_stop_str_in_output": True})
    compare_cmpl("cmpl/stop-logprobs", {"prompt": "1, 2, 3,", "max_tokens": 40, "stop": [" 7"], "logprobs": 1})
    compare_cmpl("cmpl/n2", {"prompt": p, "max_tokens": 12, "n": 2, "temperature": 0.9, "seed": 3})
    compare_cmpl("cmpl/batch", {"prompt": [p, "Once upon a time"], "max_tokens": 10})
    compare_cmpl("cmpl/batch-n2-logprobs", {"prompt": [p, "Once upon a time"], "max_tokens": 6, "n": 2,
                                             "temperature": 0.9, "seed": 5, "logprobs": 1})
    compare_cmpl("cmpl/token-prompt", {"prompt": [785, 6722, 315, 9625, 374], "max_tokens": 10, "logprobs": 0})
    compare_cmpl("cmpl/unicode", {"prompt": "Write three emoji:", "max_tokens": 16, "logprobs": 1})
    compare_cmpl("cmpl/prompt_logprobs", {"prompt": p, "max_tokens": 4, "prompt_logprobs": 1})
    compare_cmpl("cmpl/return_token_ids", {"prompt": p, "max_tokens": 6, "return_token_ids": True})
    if not begin("cmpl/beam-search"):
        return
    s, full = post("/v1/completions", {"model": model_name(), "prompt": p, "max_tokens": 8, "n": 2,
                                       "use_beam_search": True, "temperature": 0})
    report("cmpl/beam-search", [] if s == 200 and len(full.get("choices", [])) == 2 else [f"status {s}: {str(full)[:300]}"])


# ----------------------------------------------------------- anthropic
ANTH_TOOLS = [{"name": "get_weather", "description": "Get weather",
               "input_schema": WEATHER_TOOL["function"]["parameters"]},
              {"name": "get_time", "description": "Get local time",
               "input_schema": TIME_TOOL["function"]["parameters"]}]


def anthropic_stream(body, problems):
    s2, events = sse("/v1/messages", {**body, "stream": True})
    if s2 != 200:
        problems.append(f"stream status {s2}: {str(events)[:300]}")
        return None
    blocks, open_idx, stop_reason, stop_sequence, usage_in, usage_out = {}, None, None, None, None, None
    types = [ev.get("type") for _, ev in events]
    if types[:1] != ["message_start"]:
        problems.append(f"first event {types[:1]}")
    if types[-1:] != ["message_stop"]:
        problems.append(f"last event {types[-1:]}")
    for ev_name, ev in events:
        t = ev.get("type")
        if ev_name and t and ev_name != t:
            problems.append(f"event name {ev_name} != type {t}")
        if t == "message_start":
            usage_in = ev["message"]["usage"].get("input_tokens")
        elif t == "content_block_start":
            if open_idx is not None:
                problems.append(f"block {ev['index']} started while {open_idx} open")
            if ev["index"] != len(blocks):
                problems.append(f"block index {ev['index']} != expected {len(blocks)}")
            cb = ev["content_block"]
            blocks[ev["index"]] = {"type": cb["type"], "text": cb.get("text") or "",
                                   "thinking": cb.get("thinking") or "", "name": cb.get("name"),
                                   "id": cb.get("id"), "json": "", "signature": None}
            open_idx = ev["index"]
        elif t == "content_block_delta":
            if ev["index"] != open_idx:
                problems.append(f"delta for block {ev['index']} while {open_idx} open")
            d = ev["delta"]
            b = blocks.get(ev["index"])
            if b is None:
                continue
            if d["type"] == "text_delta":
                b["text"] += d["text"]
            elif d["type"] == "thinking_delta":
                b["thinking"] += d["thinking"]
            elif d["type"] == "input_json_delta":
                b["json"] += d["partial_json"]
            elif d["type"] == "signature_delta":
                b["signature"] = d["signature"]
        elif t == "content_block_stop":
            if ev["index"] != open_idx:
                problems.append(f"stop for block {ev['index']} while {open_idx} open")
            open_idx = None
        elif t == "message_delta":
            stop_reason = ev["delta"].get("stop_reason")
            stop_sequence = ev["delta"].get("stop_sequence")
            usage_out = (ev.get("usage") or {}).get("output_tokens")
            if (ev.get("usage") or {}).get("input_tokens") is not None:
                usage_in = ev["usage"]["input_tokens"]
        elif t == "error":
            problems.append(f"error event {ev}")
    if open_idx is not None:
        problems.append(f"block {open_idx} never stopped")
    for i, b in blocks.items():
        if b["type"] == "thinking" and not b["signature"]:
            problems.append(f"thinking block {i} without signature")
    return {"blocks": blocks, "stop_reason": stop_reason, "stop_sequence": stop_sequence,
            "input_tokens": usage_in, "output_tokens": usage_out}


def anth_summary_full(full):
    out = []
    for b in full["content"]:
        if b["type"] == "text":
            out.append(("text", b["text"]))
        elif b["type"] == "thinking":
            out.append(("thinking", b["thinking"]))
        elif b["type"] == "tool_use":
            out.append(("tool_use", b["name"], b["input"]))
        else:
            out.append((b["type"],))
    return out


def anth_summary_stream(st):
    out = []
    for i in sorted(st["blocks"]):
        b = st["blocks"][i]
        if b["type"] == "text":
            out.append(("text", b["text"]))
        elif b["type"] == "thinking":
            out.append(("thinking", b["thinking"]))
        elif b["type"] == "tool_use":
            out.append(("tool_use", b["name"], norm_args(b["json"] or "{}")))
        else:
            out.append((b["type"],))
    return out


def anthropic_checks():
    base = {"model": model_name(), "max_tokens": 300, "temperature": 0}
    tool_turn = [{"role": "user", "content": "What's the weather in Paris?"},
                 {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "get_weather",
                                                    "input": {"city": "Paris"}}]},
                 {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1",
                                               "content": "Sunny, 21 C"}]}]
    cases = {
        "plain": {"messages": [{"role": "user", "content": "What is the capital of France? One word."}]},
        "nothink": {"messages": [{"role": "user", "content": "What is the capital of France? One word."}],
                    "thinking": {"type": "disabled"}},
        "thinking-budget": {"messages": [{"role": "user", "content": "What is 17*23?"}],
                            "thinking": {"type": "enabled", "budget_tokens": 1024}, "max_tokens": 400},
        "stop_seq": {"messages": COUNT, "thinking": {"type": "disabled"}, "stop_sequences": ["7"]},
        "stop_seq-in-thinking": {"messages": COUNT, "stop_sequences": ["count"]},
        "tools": {"messages": [{"role": "user", "content": "What's the weather in Paris?"}],
                  "thinking": {"type": "disabled"}, "tools": ANTH_TOOLS},
        "tools-two": {"messages": [{"role": "user", "content": "Weather in Paris and time in Tokyo?"}],
                      "thinking": {"type": "disabled"}, "tools": ANTH_TOOLS},
        "tools-thinking": {"messages": [{"role": "user", "content": "What's the weather in Paris?"}],
                           "tools": ANTH_TOOLS, "max_tokens": 600},
        "tool_choice-any": {"messages": [{"role": "user", "content": "Hi there"}],
                            "thinking": {"type": "disabled"}, "tools": ANTH_TOOLS, "tool_choice": {"type": "any"}},
        "tool_choice-tool": {"messages": [{"role": "user", "content": "Weather in Rome?"}],
                             "thinking": {"type": "disabled"}, "tools": ANTH_TOOLS,
                             "tool_choice": {"type": "tool", "name": "get_time"}},
        "tool_choice-none": {"messages": [{"role": "user", "content": "Weather in Rome?"}],
                             "thinking": {"type": "disabled"}, "tools": ANTH_TOOLS, "tool_choice": {"type": "none"}},
        "no-parallel": {"messages": [{"role": "user", "content": "Weather in Paris and time in Tokyo?"}],
                        "thinking": {"type": "disabled"}, "tools": ANTH_TOOLS,
                        "tool_choice": {"type": "auto", "disable_parallel_tool_use": True}},
        "tool-result-turn": {"messages": tool_turn, "thinking": {"type": "disabled"}, "tools": ANTH_TOOLS},
        "length": {"messages": [{"role": "user", "content": "Tell me a long story."}], "max_tokens": 10},
        "length-tool": {"messages": [{"role": "user", "content": "Weather in Paris and time in Tokyo?"}],
                        "thinking": {"type": "disabled"}, "tools": ANTH_TOOLS, "max_tokens": 20},
        "system-blocks": {"system": [{"type": "text", "text": "You are terse."},
                                     {"type": "text", "text": "Answer in French."}],
                          "messages": [{"role": "user", "content": "Capital of Italy?"}],
                          "thinking": {"type": "disabled"}},
        "prefill": {"messages": [{"role": "user", "content": "Capital of Italy?"},
                                 {"role": "assistant", "content": "The capital of Italy is"}],
                    "thinking": {"type": "disabled"}, "max_tokens": 20},
        "effort-low": {"messages": [{"role": "user", "content": "Capital of Spain?"}],
                       "output_config": {"effort": "low"}},
        "json-output": {"messages": [{"role": "user", "content": "Give me a person named Ann aged 31."}],
                        "thinking": {"type": "disabled"},
                        "output_config": {"format": {"type": "json_schema", "schema": {
                            "type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                            "required": ["name", "age"], "additionalProperties": False}}}},
    }
    for name, c in cases.items():
        if not begin(f"anthropic/{name}"):
            continue
        body = {**base, **c}
        problems = []
        s1, full = post("/v1/messages", body)
        if s1 != 200:
            report(f"anthropic/{name}", [f"status {s1} {str(full)[:400]}"])
            continue
        st = anthropic_stream(body, problems)
        if st is not None:
            fb, sb = anth_summary_full(full), anth_summary_stream(st)
            if fb != sb and not (fb == [("text", "")] and sb == []):
                problems.append(f"blocks full={str(fb)[:400]} stream={str(sb)[:400]}")
            if full["stop_reason"] != st["stop_reason"]:
                problems.append(f"stop_reason full={full['stop_reason']} stream={st['stop_reason']}")
            if full.get("stop_sequence") != st["stop_sequence"]:
                problems.append(f"stop_sequence full={full.get('stop_sequence')!r} stream={st['stop_sequence']!r}")
            if full["usage"]["output_tokens"] != st["output_tokens"]:
                problems.append(f"output_tokens full={full['usage']['output_tokens']} stream={st['output_tokens']}")
            if full["usage"]["input_tokens"] != st["input_tokens"]:
                problems.append(f"input_tokens full={full['usage']['input_tokens']} stream={st['input_tokens']}")
        if any(b["type"] == "tool_use" for b in full["content"]) and full["stop_reason"] not in ("tool_use", "max_tokens"):
            problems.append(f"tool_use block but stop_reason={full['stop_reason']}")
        ct_body = {k: v for k, v in body.items() if k not in ("max_tokens", "temperature", "stop_sequences")}
        s3, ct = post("/v1/messages/count_tokens", ct_body)
        if s3 != 200:
            problems.append(f"count_tokens status {s3} {str(ct)[:300]}")
        elif ct.get("input_tokens") != full["usage"]["input_tokens"]:
            problems.append(f"count_tokens={ct.get('input_tokens')} usage.input_tokens={full['usage']['input_tokens']}")
        report(f"anthropic/{name}", problems)


# ----------------------------------------------------------- responses
def resp_summary(output):
    out = []
    for item in output:
        t = item["type"]
        if t == "message":
            out.append(("message", "".join(c.get("text", "") for c in item["content"]), item.get("status")))
        elif t == "reasoning":
            out.append(("reasoning", "".join(c.get("text", "") for c in item.get("content") or [])))
        elif t == "function_call":
            out.append(("function_call", item["name"], norm_args(item["arguments"]), item.get("status")))
        else:
            out.append((t,))
    return out


def check_responses_stream(events, problems):
    evs = [ev for name, ev in events if name != "[DONE]"]
    seqs = [ev.get("sequence_number") for ev in evs]
    if seqs != list(range(len(seqs))):
        problems.append(f"sequence_number not 0..{len(seqs) - 1}: {seqs[:6]}...{seqs[-3:]}")
    types = [ev.get("type") for ev in evs]
    if types[:2] != ["response.created", "response.in_progress"]:
        problems.append(f"first events {types[:2]}")
    if not types or types[-1] not in ("response.completed", "response.incomplete", "response.failed"):
        problems.append(f"last event {types[-1:]}")
    added, done = {}, {}
    item_index = {}
    parts_open = set()
    text_acc, args_acc, reason_acc = defaultdict(str), defaultdict(str), defaultdict(str)
    for ev in evs:
        t = ev.get("type")
        if t == "response.output_item.added":
            oi = ev["output_index"]
            if oi in added:
                problems.append(f"output_index {oi} added twice")
            if oi != len(added):
                problems.append(f"output_index {oi} added out of order (expected {len(added)})")
            added[oi] = ev["item"]
            item_index[ev["item"].get("id")] = oi
        elif t == "response.output_item.done":
            oi = ev["output_index"]
            if oi not in added:
                problems.append(f"output_index {oi} done without added")
            elif ev["item"].get("id") != added[oi].get("id"):
                problems.append(f"item id changed added={added[oi].get('id')} done={ev['item'].get('id')}")
            if oi in done:
                problems.append(f"output_index {oi} done twice")
            done[oi] = ev["item"]
        elif t == "response.content_part.added":
            parts_open.add((ev["item_id"], ev["content_index"]))
        elif t == "response.content_part.done":
            parts_open.discard((ev["item_id"], ev["content_index"]))
        elif t in ("response.output_text.delta", "response.function_call_arguments.delta",
                   "response.reasoning_text.delta"):
            if ev.get("item_id") not in item_index:
                problems.append(f"{t} for unknown item {ev.get('item_id')}")
            elif item_index[ev["item_id"]] in done:
                problems.append(f"{t} after item done")
            acc = {"response.output_text.delta": text_acc, "response.function_call_arguments.delta": args_acc,
                   "response.reasoning_text.delta": reason_acc}[t]
            acc[(ev.get("item_id"), ev.get("content_index"))] += ev["delta"]
        elif t == "response.output_text.done":
            got = text_acc[(ev["item_id"], ev.get("content_index"))]
            if ev["text"] != got:
                problems.append(f"output_text.done {ev['text']!r} != deltas {got!r}")
        elif t == "response.reasoning_text.done":
            got = reason_acc[(ev["item_id"], ev.get("content_index"))]
            if ev["text"] != got:
                problems.append(f"reasoning_text.done {ev['text'][-80:]!r} != deltas {got[-80:]!r}")
        elif t == "response.function_call_arguments.done":
            got = args_acc[(ev["item_id"], None)] or args_acc[(ev["item_id"], ev.get("content_index"))]
            if ev["arguments"] != got:
                problems.append(f"function_call_arguments.done {ev['arguments']!r} != deltas {got!r}")
    if set(added) != set(done):
        problems.append(f"items added {sorted(added)} done {sorted(done)}")
    if parts_open:
        problems.append(f"content parts never done: {parts_open}")
    final = evs[-1].get("response") if evs else None
    if final:
        final_ids = [it.get("id") for it in final["output"]]
        done_ids = [done[k].get("id") for k in sorted(done)]
        if final_ids != done_ids:
            problems.append(f"final output ids {final_ids} != streamed {done_ids}")
        for k in sorted(done):
            fi = final["output"][k] if k < len(final["output"]) else None
            if fi is not None and resp_summary([fi]) != resp_summary([done[k]]):
                problems.append(f"item {k} done={resp_summary([done[k]])} final={resp_summary([fi])}")
    return final


def responses_checks():
    base = {"model": model_name(), "temperature": 0}
    rtools = [{"type": "function", "name": t["function"]["name"], "description": t["function"]["description"],
               "parameters": t["function"]["parameters"]} for t in TOOLS]
    cases = {
        "plain": {"input": "What is the capital of France? One word.", "max_output_tokens": 300},
        "nothink": {"input": "What is the capital of France? One word.", "max_output_tokens": 60,
                    "reasoning": {"effort": "none"}},
        "length": {"input": "Tell me a long story.", "max_output_tokens": 12},
        "length-nothink": {"input": "Tell me a long story.", "max_output_tokens": 12, "reasoning": {"effort": "none"}},
        "tools": {"input": "What's the weather in Paris?", "max_output_tokens": 500, "tools": rtools},
        "tools-two-nothink": {"input": "Weather in Paris and time in Tokyo?", "max_output_tokens": 200,
                              "tools": rtools, "reasoning": {"effort": "none"}},
        "tools-required": {"input": "Hi", "max_output_tokens": 200, "tools": rtools, "tool_choice": "required",
                           "reasoning": {"effort": "none"}},
        "tools-named": {"input": "Weather in Rome?", "max_output_tokens": 200, "tools": rtools,
                        "tool_choice": {"type": "function", "name": "get_time"}, "reasoning": {"effort": "none"}},
        "tool-output-turn": {"input": [
            {"role": "user", "content": "What's the weather in Paris?"},
            {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\": \"Paris\"}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "Sunny, 21 C"}],
            "tools": rtools, "max_output_tokens": 200, "reasoning": {"effort": "none"}},
        "instructions": {"instructions": "Answer in French.", "input": "Capital of Italy?", "max_output_tokens": 300},
        "logprobs": {"input": "Capital of Italy? One word.", "max_output_tokens": 60, "top_logprobs": 2,
                     "include": ["message.output_text.logprobs"], "reasoning": {"effort": "none"}},
        "json-schema": {"input": "Give me a person named Ann aged 31.", "max_output_tokens": 300,
                        "reasoning": {"effort": "none"},
                        "text": {"format": {"type": "json_schema", "name": "person", "schema": {
                            "type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                            "required": ["name", "age"], "additionalProperties": False}}}},
    }
    for name, c in cases.items():
        if not begin(f"responses/{name}"):
            continue
        body = {**base, **c}
        problems = []
        s1, full = post("/v1/responses", body)
        if s1 != 200:
            report(f"responses/{name}", [f"status {s1} {str(full)[:400]}"])
            continue
        s2, events = sse("/v1/responses", {**body, "stream": True})
        if s2 != 200:
            report(f"responses/{name}", [f"stream status {s2}: {str(events)[:300]}"])
            continue
        final = check_responses_stream(events, problems)
        if final is None:
            problems.append("no terminal response")
        else:
            a, b = resp_summary(full["output"]), resp_summary(final["output"])
            if a != b:
                problems.append(f"output full={str(a)[:500]} stream={str(b)[:500]}")
            if full["status"] != final["status"]:
                problems.append(f"status full={full['status']} stream={final['status']}")
            if full.get("incomplete_details") != final.get("incomplete_details"):
                problems.append(f"incomplete_details full={full.get('incomplete_details')} "
                                f"stream={final.get('incomplete_details')}")
            for k in ("input_tokens", "output_tokens", "total_tokens"):
                if full["usage"][k] != final["usage"][k]:
                    problems.append(f"usage.{k} full={full['usage'][k]} stream={final['usage'][k]}")
            fr = (full["usage"].get("output_tokens_details") or {}).get("reasoning_tokens")
            sr = (final["usage"].get("output_tokens_details") or {}).get("reasoning_tokens")
            if fr != sr:
                problems.append(f"reasoning_tokens full={fr} stream={sr}")
            if "logprobs" in name:
                fl = [lp["token"] for it in full["output"] if it["type"] == "message"
                      for c in it["content"] for lp in (c.get("logprobs") or [])]
                sl = [lp["token"] for it in final["output"] if it["type"] == "message"
                      for c in it["content"] for lp in (c.get("logprobs") or [])]
                if fl != sl:
                    problems.append(f"logprob tokens full={fl[:8]} stream={sl[:8]}")
        report(f"responses/{name}", problems)
    # previous_response_id round trip
    if not begin("responses/previous_response_id"):
        return
    problems = []
    s, r1 = post("/v1/responses", {**base, "input": "My name is Ann. Reply OK.", "max_output_tokens": 40,
                                   "reasoning": {"effort": "none"}, "store": True})
    if s != 200:
        problems.append(f"first turn {s} {str(r1)[:200]}")
    else:
        s, r2 = post("/v1/responses", {**base, "input": "What is my name?", "max_output_tokens": 40,
                                       "reasoning": {"effort": "none"}, "previous_response_id": r1["id"]})
        if s != 200:
            problems.append(f"second turn {s} {str(r2)[:300]}")
        s, got = client.get(f"/v1/responses/{r1['id']}").status_code, None
        if s != 200:
            problems.append(f"retrieve status {s}")
    report("responses/previous_response_id", problems)


SUITES = {"chat": chat_checks, "tokenize": tokenize_checks, "cmpl": completion_checks,
          "anthropic": anthropic_checks, "responses": responses_checks}
for sname, fn in SUITES.items():
    if ONLY and sname not in ONLY:
        continue
    print(f"===== {sname}", flush=True)
    try:
        fn()
    except Exception:
        traceback.print_exc()
        FAILS.append(f"{sname}: exception {traceback.format_exc()[-300:]}")
if RECORD_PATH:
    with open(RECORD_PATH, "w", encoding="utf-8") as f:
        json.dump(RECORD, f, ensure_ascii=False, indent=1)
    print(f"recorded {len(RECORD)} responses to {RECORD_PATH}")
print(f"\n{len(FAILS)} failure(s)")
for f in FAILS:
    print(" -", f[:700])
