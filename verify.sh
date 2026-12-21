#!/usr/bin/env bash
# Quick post-start verification for the DeepSeek-V4.1 vLLM deployment.
set -euo pipefail
BASE="http://127.0.0.1:8000"
API_KEY="${API_KEY:-$(cat /opt/deepseek/api_key.txt 2>/dev/null || true)}"
AUTH=()
if [[ -n "$API_KEY" ]]; then AUTH=(-H "Authorization: Bearer $API_KEY"); fi
export VLLM_API_KEY="$API_KEY"
echo "== /health =="
curl -sS --max-time 10 "$BASE/health" -w '\nHTTP %{http_code}\n'
echo "== /v1/models =="
curl -sS --max-time 10 "${AUTH[@]}" "$BASE/v1/models" | python3 -c '
import sys, json
d = json.load(sys.stdin)
for m in d["data"]:
    print(m["id"], "max_model_len=", m.get("max_model_len"), "context=", m.get("max_model_len"))
'
echo "== non-streaming chat (no thinking) =="
curl -sS --max-time 60 "${AUTH[@]}" "$BASE/v1/chat/completions" -H 'Content-Type: application/json' -d '{
  "model": "deepseek-v4.1-flash-1214-uncensored",
  "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
  "max_tokens": 16,
  "temperature": 0,
  "chat_template_kwargs": {"thinking": false}
}' | python3 -c '
import sys, json
d = json.load(sys.stdin)
print("content:", repr(d["choices"][0]["message"].get("content")))
print("usage:", d.get("usage"))
'
echo "== streaming chat (thinking on) =="
python3 - <<'PY'
import json, urllib.request
req = urllib.request.Request(
    "http://127.0.0.1:8000/v1/chat/completions",
    data=json.dumps({
        "model": "deepseek-v4.1-flash-1214-uncensored",
        "messages": [{"role": "user", "content": "What is 17*19? Answer briefly."}],
        "max_tokens": 64,
        "temperature": 0.6,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode(),
    headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + __import__("os").environ["VLLM_API_KEY"]} if __import__("os").environ.get("VLLM_API_KEY") else {})},
)
chunks, content, reasoning, usage = 0, [], [], None
with urllib.request.urlopen(req, timeout=120) as r:
    for raw in r:
        line = raw.decode().strip()
        if not line.startswith("data: "):
            continue
        payload = line[6:]
        if payload == "[DONE]":
            break
        obj = json.loads(payload)
        chunks += 1
        choice = (obj.get("choices") or [{}])[0]
        delta = choice.get("delta") or {}
        if delta.get("content"):
            content.append(delta["content"])
        if delta.get("reasoning_content") or delta.get("reasoning"):
            reasoning.append(delta.get("reasoning_content") or delta.get("reasoning"))
        if obj.get("usage"):
            usage = obj["usage"]
print("chunks:", chunks, "content:", repr("".join(content))[:200], "reasoning_len:", len("".join(reasoning)))
print("usage:", usage)
PY
echo "== tool call parser =="
curl -sS --max-time 60 "${AUTH[@]}" "$BASE/v1/chat/completions" -H 'Content-Type: application/json' -d '{
  "model": "deepseek-v4.1-flash-1214-uncensored",
  "messages": [{"role": "user", "content": "What is the weather in Paris? Use the weather tool."}],
  "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
  "tool_choice": "auto",
  "max_tokens": 128,
  "temperature": 0,
  "chat_template_kwargs": {"thinking": false}
}' | python3 -c '
import sys, json
d = json.load(sys.stdin)
m = d["choices"][0]["message"]
print("tool_calls:", m.get("tool_calls"))
print("finish_reason:", d["choices"][0].get("finish_reason"))
'
echo "== vision input =="
python3 - <<'PY'
import base64, io, json, urllib.request
# minimal 16x16 red PNG generated without external deps
import zlib, struct
def png(w, h, rgb):
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))
    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
b64 = base64.b64encode(png(32, 32, (220, 30, 30))).decode()
body = {
    "model": "deepseek-v4.1-flash-1214-uncensored",
    "messages": [{"role": "user", "content": [
        {"type": "text", "text": "What color is this image? One word."},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
    ]}],
    "max_tokens": 32,
    "temperature": 0,
    "chat_template_kwargs": {"thinking": False},
}
_hdr = {"Content-Type": "application/json"}
if __import__("os").environ.get("VLLM_API_KEY"):
    _hdr["Authorization"] = "Bearer " + __import__("os").environ["VLLM_API_KEY"]
req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions",
                             data=json.dumps(body).encode(),
                             headers=_hdr)
try:
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.load(r)
    print("vision reply:", repr(d["choices"][0]["message"].get("content")))
    print("usage:", d.get("usage"))
except Exception as e:
    print("vision test error:", repr(e))
PY
