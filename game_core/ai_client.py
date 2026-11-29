"""
A tiny AI client (Python standard library only - no pip installs).

Plain idea:
1. Ask the shared Gemma gateway first (an "OpenAI-compatible" chat API).
2. If it fails, ask the optional local vLLM server.
3. If both fail, raise AIUnavailable - the game then uses scripted characters and a
   rule-based judge, so it is ALWAYS playable, even offline.

A server that just failed is skipped for 30 seconds ("circuit breaker"), so players
do not wait on the same timeout again and again. A request the server refuses as
too long or invalid (HTTP 400/413/422) does not count: the server is up.
"""
from __future__ import annotations

import json
import socket
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

SKIP_SECONDS = 30
# A server that answers and refuses ONE request (400 e.g. "too long for my context", 413, 422) is up: that does not
# make every other player skip it. Errors, timeouts, 5xx and 429 still do.
REFUSED = (400, 413, 422)
_skip_until: dict[str, float] = {}
_lock = threading.Lock()


class AIUnavailable(Exception):
    """No AI server could answer."""


def _providers(cfg: dict) -> list[dict]:
    ai = cfg.get("ai", {})
    found = []
    if ai.get("gateway_url"):
        found.append({"name": "gateway", "url": ai["gateway_url"].rstrip("/"), "key": ai.get("gateway_key", ""),
                      "model": ai.get("gateway_model", "gemma")})
    if ai.get("local_url"):
        found.append({"name": "local", "url": ai["local_url"].rstrip("/"), "key": ai.get("local_key", ""),
                      "model": ai.get("local_model", "local-gemma")})
    return found


def normalize(messages: list[dict]) -> list[dict]:
    """Gemma needs strictly alternating user/assistant turns and has no system role:
    fold the system text into the first user turn and merge neighbouring same-role turns."""
    system = "\n\n".join(str(m["content"]) for m in messages if m["role"] == "system")
    merged: list[dict] = []
    for m in messages:
        if m["role"] == "system":
            continue
        if merged and merged[-1]["role"] == m["role"]:
            merged[-1] = {"role": m["role"], "content": merged[-1]["content"] + "\n\n" + str(m["content"])}
        else:
            merged.append({"role": m["role"], "content": str(m["content"])})
    if not merged or merged[0]["role"] != "user":
        merged.insert(0, {"role": "user", "content": "Begin."})
    if system:
        merged[0]["content"] = f"{system}\n\n{merged[0]['content']}"
    return merged


CONNECT_SECONDS = 3      # an unreachable AI server is detected this fast (a slow one still gets its full timeout)


def _reachable(url: str) -> None:
    """Fail fast when the AI server's computer is off: a plain TCP connection must open within 3 seconds."""
    parts = urllib.parse.urlsplit(url)
    port = parts.port or (443 if parts.scheme == "https" else 80)
    socket.create_connection((parts.hostname, port), timeout=CONNECT_SECONDS).close()


def _post(url: str, key: str, payload: dict, timeout: float) -> dict:
    _reachable(url)
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, method="POST", headers={"Content-Type": "application/json"})
    if key:
        request.add_header("Authorization", f"Bearer {key}")
    with urllib.request.urlopen(request, timeout=timeout) as response:      # noqa: S310 (configured URL)
        return json.loads(response.read().decode("utf-8"))


def chat(cfg: dict, messages: list[dict], *, max_tokens: int = 600, temperature: float = 0.4,
         json_mode: bool = False) -> tuple[str, str]:
    """Send a conversation; returns (reply_text, provider_name). Raises AIUnavailable."""
    providers = _providers(cfg)
    if not providers:
        raise AIUnavailable("no AI server configured")
    timeout = float(cfg.get("ai", {}).get("timeout_seconds", 60))
    shaped = normalize(messages)
    errors = []
    for index, p in enumerate(providers):
        is_last = index == len(providers) - 1
        with _lock:
            skipped = _skip_until.get(p["name"], 0) > time.monotonic() and not is_last
        if skipped:
            errors.append(f"{p['name']}: skipped (failed recently)")
            continue
        payload = {"model": p["model"], "messages": shaped, "max_tokens": max_tokens, "temperature": temperature}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            try:
                data = _post(p["url"] + "/chat/completions", p["key"], payload, timeout)
            except urllib.error.HTTPError as exc:
                if exc.code == 400 and json_mode:            # a server without JSON mode: try plain text
                    payload.pop("response_format", None)
                    data = _post(p["url"] + "/chat/completions", p["key"], payload, timeout)
                else:
                    raise
            content = data["choices"][0]["message"].get("content") or ""
            if isinstance(content, list):
                content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
            text = re.sub(r"<think>.*?</think>", "", str(content), flags=re.S).strip()
            if not text:
                raise ValueError("empty reply")
            with _lock:
                _skip_until.pop(p["name"], None)
            return text, p["name"]
        except Exception as exc:                              # network error, timeout, bad reply... or a refusal
            if not (isinstance(exc, urllib.error.HTTPError) and exc.code in REFUSED):
                with _lock:
                    _skip_until[p["name"]] = time.monotonic() + SKIP_SECONDS
            errors.append(f"{p['name']}: {type(exc).__name__}: {str(exc)[:120]}")
    raise AIUnavailable("; ".join(errors))


def status(cfg: dict) -> list[dict]:
    """Quick reachability check of each AI server (used by the start page)."""
    out = []
    for p in _providers(cfg):
        request = urllib.request.Request(p["url"] + "/models")
        if p["key"]:
            request.add_header("Authorization", f"Bearer {p['key']}")
        try:
            with urllib.request.urlopen(request, timeout=3) as response:      # noqa: S310
                ok = response.status == 200
        except Exception:
            ok = False
        out.append({"name": p["name"], "url": p["url"], "ok": ok})
    return out
