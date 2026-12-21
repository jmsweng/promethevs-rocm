#!/usr/bin/env python3
"""
Stdlib-only OpenAI-compatible HTTP proxy for promethevs-server.
Listens on 127.0.0.1:8100 (configurable via PROMETHEVS_PROXY_PORT)
and forwards completions to PROMETHEVS_ENGINE_URL (default http://127.0.0.1:8099).
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import os
import re
import time
import urllib.error
import urllib.request
import uuid

ENGINE_URL = os.environ.get("PROMETHEVS_ENGINE_URL", "http://127.0.0.1:8099").rstrip("/")
PROXY_HOST = os.environ.get("PROMETHEVS_PROXY_HOST", "127.0.0.1")
PROXY_PORT = int(os.environ.get("PROMETHEVS_PROXY_PORT", "8100"))
MODEL_ID = os.environ.get("PROMETHEVS_MODEL_ID", "deepseek-v4.1-flash")
ENCODING_PATH = os.environ.get("PROMETHEVS_ENCODING_PATH", "")

DSML_INVOKE_RE = re.compile(
    r'<｜DSML｜\s*invoke\s+name="([^"]+)"\s*>(.*?)</｜DSML｜\s*invoke\s*>',
    re.DOTALL,
)
DSML_PARAM_RE = re.compile(
    r'<｜DSML｜\s*parameter\s+name="([^"]+)"(?:\s+string="(true|false)")?\s*>(.*?)</｜DSML｜\s*parameter\s*>',
    re.DOTALL,
)
DSML_BLOCK_RE = re.compile(
    r'<｜DSML｜\s*function_calls\s*>.*?</｜DSML｜\s*function_calls\s*>',
    re.DOTALL,
)


def _load_official_encoding():
    if not ENCODING_PATH or not os.path.isfile(ENCODING_PATH):
        return None
    try:
        spec = importlib.util.spec_from_file_location("ds_encoding", ENCODING_PATH)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    except Exception:
        return None
    return None


_OFFICIAL_ENC = _load_official_encoding()


def encode_messages(messages, tools=None, thinking=True):
    """Encode OpenAI messages (+ optional tools) into DeepSeek-V4.1 prompt text."""
    if _OFFICIAL_ENC is not None and hasattr(_OFFICIAL_ENC, "encode_messages"):
        try:
            return _OFFICIAL_ENC.encode_messages(messages, tools=tools)
        except Exception:
            pass

    parts = ["<｜begin▁of▁sentence｜>"]
    sys_chunks = []
    conv_msgs = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content") or ""
        if role == "system":
            sys_chunks.append(content)
        else:
            conv_msgs.append(m)

    if tools:
        tool_desc = json.dumps(tools, ensure_ascii=False)
        sys_chunks.append(
            "You have access to the following tools. To call a tool, emit:\n"
            "<｜DSML｜function_calls>\n"
            '<｜DSML｜ invoke name="TOOL_NAME">\n'
            '<｜DSML｜ parameter name="ARG" string="true">VALUE</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>\n"
            "</｜DSML｜function_calls>\n"
            f"Tools: {tool_desc}"
        )

    if sys_chunks:
        parts.append("\n\n".join(sys_chunks))

    for m in conv_msgs:
        role = m.get("role", "user")
        content = m.get("content") or ""
        if role == "user":
            parts.append(f"<｜User｜>{content}<｜Assistant｜>")
        elif role == "assistant":
            parts.append(f"{content}<｜end▁of▁sentence｜>")
        elif role == "tool":
            name = m.get("name", "tool")
            parts.append(f"<｜User｜>[Tool {name} result]: {content}<｜Assistant｜>")

    if not conv_msgs or conv_msgs[-1].get("role") != "user":
        if not parts[-1].endswith("<｜Assistant｜>"):
            parts.append("<｜Assistant｜>")

    if thinking:
        parts.append("<think>\n")
    return "".join(parts)


def parse_assistant_output(raw_text):
    """Split </think> reasoning and <｜DSML｜ invoke ...> tool calls from model output."""
    if _OFFICIAL_ENC is not None and hasattr(_OFFICIAL_ENC, "parse_message_from_completion_text"):
        try:
            parsed = _OFFICIAL_ENC.parse_message_from_completion_text(raw_text, "assistant")
            if isinstance(parsed, dict):
                return (
                    parsed.get("content", ""),
                    parsed.get("reasoning_content"),
                    parsed.get("tool_calls"),
                )
        except Exception:
            pass

    reasoning = None
    body = raw_text
    if "</think>" in body:
        idx = body.index("</think>")
        reasoning = body[:idx].replace("<think>", "").strip()
        body = body[idx + len("</think>") :].lstrip("\n")

    tool_calls = []
    for m in DSML_INVOKE_RE.finditer(body):
        fn_name = m.group(1).strip()
        inner = m.group(2)
        args = {}
        for pm in DSML_PARAM_RE.finditer(inner):
            pname = pm.group(1).strip()
            is_str = pm.group(2)
            pval_raw = pm.group(3)
            if is_str == "false":
                try:
                    args[pname] = json.loads(pval_raw)
                except Exception:
                    args[pname] = pval_raw
            else:
                args[pname] = pval_raw
        tool_calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            }
        )

    if tool_calls:
        body = DSML_BLOCK_RE.sub("", body)
        body = DSML_INVOKE_RE.sub("", body).strip()

    return body, reasoning, (tool_calls if tool_calls else None)


def engine_get(path):
    req = urllib.request.Request(f"{ENGINE_URL}{path}", method="GET")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def engine_post_json(path, payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{ENGINE_URL}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        # Quiet by default unless PROMETHEVS_PROXY_VERBOSE=1
        if os.environ.get("PROMETHEVS_PROXY_VERBOSE") == "1":
            super().log_message(fmt, *args)

    def _send_json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/health":
            try:
                _, eng = engine_get("/health")
                self._send_json(200, {"status": "ok", "engine": eng})
            except Exception as e:
                self._send_json(503, {"status": "degraded", "error": str(e)})
        elif path == "/v1/models":
            try:
                engine_get("/health")
            except Exception as e:
                self._send_json(503, {"error": f"engine not ready: {e}"})
                return
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": MODEL_ID,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "promethevs-rocm",
                        }
                    ],
                },
            )
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        path = self.path.split("?")[0]
        if path != "/v1/chat/completions":
            self._send_json(404, {"error": "not found"})
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception as e:
            self._send_json(400, {"error": f"invalid json: {e}"})
            return

        messages = body.get("messages", [])
        tools = body.get("tools")
        stream = bool(body.get("stream", False))
        max_tokens = int(body.get("max_tokens") or 512)
        model_name = body.get("model", MODEL_ID)
        scf_margin = float(body.get("scf_margin") if body.get("scf_margin") is not None else -1.0)

        prompt = encode_messages(messages, tools=tools, thinking=True)
        print(f"[proxy.py] POST /v1/chat/completions stream={stream} max_tokens={max_tokens} prompt_chars={len(prompt)}", flush=True)
        eng_payload = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "stream": stream,
            "scf_margin": scf_margin,
        }

        comp_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if not stream:
            try:
                _, eng_resp = engine_post_json("/completion", eng_payload)
            except urllib.error.URLError as e:
                self._send_json(502, {"error": f"engine unreachable: {e}"})
                return
            except Exception as e:
                self._send_json(500, {"error": str(e)})
                return

            raw_text = eng_resp.get("content", "")
            content, reasoning, tool_calls = parse_assistant_output(raw_text)
            timings = eng_resp.get("timings", {})

            msg = {"role": "assistant", "content": content}
            if reasoning is not None:
                msg["reasoning_content"] = reasoning
            if tool_calls is not None:
                msg["tool_calls"] = tool_calls

            finish_reason = "tool_calls" if tool_calls else "stop"
            prompt_n = int(timings.get("prompt_n", 0))
            pred_n = int(timings.get("predicted_n", 0))

            self._send_json(
                200,
                {
                    "id": comp_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": msg,
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_n,
                        "completion_tokens": pred_n,
                        "total_tokens": prompt_n + pred_n,
                    },
                    "timings": timings,
                },
            )
            return

        # Streaming SSE
        data = json.dumps(eng_payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{ENGINE_URL}/completion",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            upstream = urllib.request.urlopen(req, timeout=300)
        except Exception as e:
            self._send_json(502, {"error": f"engine stream error: {e}"})
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        def write_sse(obj):
            line = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
            self.wfile.write(line)
            self.wfile.flush()

        write_sse(
            {
                "id": comp_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
        )

        try:
            while True:
                raw_line = upstream.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload_str = line[5:].strip()
                if not payload_str:
                    continue
                evt = json.loads(payload_str)
                if evt.get("stop"):
                    write_sse(
                        {
                            "id": comp_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            "timings": evt.get("timings", {}),
                        }
                    )
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    break
                piece = evt.get("content", "")
                if piece:
                    write_sse(
                        {
                            "id": comp_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [
                                {"index": 0, "delta": {"content": piece}, "finish_reason": None}
                            ],
                        }
                    )
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            upstream.close()


def main():
    server = ThreadingHTTPServer((PROXY_HOST, PROXY_PORT), ProxyHandler)
    print(f"[proxy.py] Ready on port {PROXY_PORT} (http://{PROXY_HOST}:{PROXY_PORT}/v1 -> {ENGINE_URL})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
