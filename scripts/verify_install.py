#!/usr/bin/env python3
"""
Stdlib-only end-to-end verifier for promethevs-server + OpenAI proxy.py.
Tests: /health, /v1/models, non-streamed chat, streamed chat, tool-call request, and /audit.
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def http_get_json(url, timeout=15):
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200, f"GET {url} returned {resp.status}"
        return json.loads(resp.read().decode("utf-8"))


def http_post_json(url, payload, timeout=120):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200, f"POST {url} returned {resp.status}"
        return json.loads(resp.read().decode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description="Verify Promethevs-ROCm server & proxy")
    parser.add_argument("--proxy-url", default="http://127.0.0.1:8100", help="Proxy base URL")
    parser.add_argument("--engine-url", default="http://127.0.0.1:8099", help="Engine base URL")
    parser.add_argument("--speed", action="store_true", help="Report decode throughput (tok/s)")
    args = parser.parse_args()

    proxy = args.proxy_url.rstrip("/")
    engine = args.engine_url.rstrip("/")

    # 1. /health (engine + proxy)
    eng_health = http_get_json(f"{engine}/health")
    assert eng_health.get("status") == "ok", f"Engine health failed: {eng_health}"
    print(f"[PASS] GET {engine}/health -> {eng_health}")

    prx_health = http_get_json(f"{proxy}/health")
    assert prx_health.get("status") == "ok", f"Proxy health failed: {prx_health}"
    print(f"[PASS] GET {proxy}/health -> {prx_health}")

    # 2. /v1/models
    models = http_get_json(f"{proxy}/v1/models")
    assert models.get("object") == "list" and len(models.get("data", [])) >= 1
    model_id = models["data"][0]["id"]
    print(f"[PASS] GET {proxy}/v1/models -> {model_id}")

    # 3. Non-streamed chat
    t0 = time.perf_counter()
    chat_resp = http_post_json(
        f"{proxy}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Say hello in one sentence."}],
            "max_tokens": 32,
            "stream": False,
        },
    )
    dt = time.perf_counter() - t0
    assert chat_resp.get("object") == "chat.completion"
    assert len(chat_resp.get("choices", [])) == 1
    msg = chat_resp["choices"][0]["message"]
    assert msg.get("role") == "assistant"
    timings = chat_resp.get("timings", {})
    msg_extra = ""
    if args.speed:
        tps = timings.get("predicted_per_second", 0.0)
        msg_extra = f" (speed={tps:.2f} tok/s, wall={dt:.2f}s)"
    print(f"[PASS] POST {proxy}/v1/chat/completions (non-stream){msg_extra}")

    # 4. Streamed chat
    req_data = json.dumps(
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Count from 1 to 5."}],
            "max_tokens": 24,
            "stream": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{proxy}/v1/chat/completions",
        data=req_data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    chunks = 0
    saw_done = False
    with urllib.request.urlopen(req, timeout=120) as resp:
        assert resp.status == 200
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                saw_done = True
                break
            obj = json.loads(payload)
            assert obj.get("object") == "chat.completion.chunk"
            chunks += 1
    assert saw_done and chunks >= 1, f"Stream check failed: chunks={chunks}, saw_done={saw_done}"
    print(f"[PASS] POST {proxy}/v1/chat/completions (stream, {chunks} chunks, [DONE])")

    # 5. Tool-call request
    tool_resp = http_post_json(
        f"{proxy}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Check weather in Austin, TX."}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather for a city",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
            "max_tokens": 32,
            "stream": False,
        },
    )
    assert tool_resp.get("object") == "chat.completion"
    assert len(tool_resp.get("choices", [])) == 1
    print(f"[PASS] POST {proxy}/v1/chat/completions (tools)")

    # 6. /audit
    audit_resp = http_post_json(
        f"{engine}/audit",
        {"prompt": "Verify speculative overturn audit.", "n_predict": 16, "gate": 0.45},
    )
    assert audit_resp.get("ok") is True, f"Audit failed: {audit_resp}"
    print(f"[PASS] POST {engine}/audit -> {audit_resp}")

    print("ALL VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
