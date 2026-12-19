# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""Run mv2_forecaster through an Anthropic Messages API gateway.

mv2_forecaster speaks only the OpenAI-style ``POST {LLM_BASE_URL}/chat/completions``.
Some gateways (including the one MV2's runs use) serve only Anthropic's
``POST {base}/v1/messages``. This launcher swaps ``mv2_forecaster.http_json`` for a
wrapper that turns each chat-completions call into a Messages call and turns the answer
back into the chat-completions shape. Every other HTTP call (Metaculus, Manifold) goes
to the original function, unchanged.

Usage (same flags as mv2_forecaster.py):
    python anthropic_route.py --selftest      # one tiny LLM call through the route, no Metaculus
    python anthropic_route.py [mv2_forecaster flags]

Environment (names only; never log the values):
    ANTHROPIC_API_KEY or LLM_API_KEY          gateway key
    ANTHROPIC_BASE_URL or LLM_BASE_URL        gateway base, e.g. https://gateway.example (".../v1" is fine too)
    FORECAST_MODELS                           required, comma-separated Claude model names
                                              ("anthropic/" prefixes are stripped)
    RESEARCH_MODEL                            optional, as in mv2_forecaster
    FORECASTER_RESEARCH = model | off         "model" (default): the research call runs without the
                                              OpenRouter web plugin (model knowledge only);
                                              "off": the research call returns empty text, no LLM call
    FORECASTER_MAX_TOKENS                     default 4096
    FORECASTER_NO_TEMPERATURE = 1             leave temperature out (for models that reject it)
"""
import inspect
import json
import os
import sys
import urllib.error
import urllib.request

ANTHROPIC_VERSION = "2023-06-01"


def messages_url(base):
    base = (base or "").strip().rstrip("/")
    if not base:
        raise ValueError("set ANTHROPIC_BASE_URL or LLM_BASE_URL")
    if base.endswith("/v1/messages"):
        return base
    if base.endswith("/v1"):
        return base + "/messages"
    return base + "/v1/messages"


def model_name(model):
    model = (model or "").strip()
    return model.split("/", 1)[1] if model.startswith("anthropic/") else model


def to_messages_body(body, max_tokens=4096, send_temperature=True):
    msgs = body.get("messages") or []
    out = {
        "model": model_name(body.get("model")),
        "max_tokens": int(max_tokens),
        "messages": [{"role": m["role"], "content": m.get("content") or ""}
                     for m in msgs if m.get("role") in ("user", "assistant")],
    }
    system = [m.get("content") or "" for m in msgs if m.get("role") == "system"]
    if system:
        out["system"] = "\n\n".join(system)
    if send_temperature and body.get("temperature") is not None:
        out["temperature"] = max(0.0, min(1.0, float(body["temperature"])))
    return out


def from_messages_response(resp):
    blocks = resp.get("content") or []
    text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


def _empty():
    return {"choices": [{"message": {"role": "assistant", "content": ""}}]}


def is_chat_call(method, url):
    return str(method).upper() == "POST" and str(url).rstrip("/").endswith("/chat/completions")


def make_http_json(original, base, api_key, research="model", max_tokens=4096,
                   send_temperature=True, opener=None):
    """Return an http_json replacement that routes chat-completions calls to /v1/messages."""
    opener = opener or urllib.request.urlopen
    url_out = messages_url(base)

    def http_json(method, url, *args, **kwargs):
        if not is_chat_call(method, url):
            return original(method, url, *args, **kwargs)
        body = kwargs.get("body", args[0] if args else None) or {}
        if body.get("plugins") and research == "off":
            return _empty()
        payload = to_messages_body(body, max_tokens, send_temperature)
        req = urllib.request.Request(
            url_out, data=json.dumps(payload).encode("utf-8"), method="POST",
            headers={"content-type": "application/json", "x-api-key": api_key,
                     "authorization": "Bearer " + api_key,
                     "anthropic-version": ANTHROPIC_VERSION})
        timeout = kwargs.get("timeout", 300)
        try:
            with opener(req, timeout=timeout) as r:
                data = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:300]
            except Exception:
                pass
            raise RuntimeError(f"messages call failed: HTTP {e.code} at {url_out}: {detail}") from None
        return from_messages_response(data)

    return http_json


def settings(env=None):
    env = os.environ if env is None else env
    key = (env.get("ANTHROPIC_API_KEY") or env.get("LLM_API_KEY") or "").strip()
    base = (env.get("ANTHROPIC_BASE_URL") or env.get("ANTHROPIC_API_BASE") or env.get("LLM_BASE_URL") or "").strip()
    models = [m.strip() for m in (env.get("FORECAST_MODELS") or "").split(",") if m.strip()]
    research = (env.get("FORECASTER_RESEARCH") or "model").strip().lower()
    if research not in ("model", "off"):
        research = "model"
    max_tokens = int(env.get("FORECASTER_MAX_TOKENS") or 4096)
    send_temperature = (env.get("FORECASTER_NO_TEMPERATURE") or "").strip() not in ("1", "true", "yes")
    missing = [n for n, v in (("ANTHROPIC_API_KEY or LLM_API_KEY", key),
                              ("ANTHROPIC_BASE_URL or LLM_BASE_URL", base),
                              ("FORECAST_MODELS", models)) if not v]
    return {"key": key, "base": base, "models": models, "research": research,
            "max_tokens": max_tokens, "send_temperature": send_temperature, "missing": missing}


def install(module, cfg):
    """Patch module.http_json and make sure mv2_forecaster's own checks see a key and base URL."""
    module.http_json = make_http_json(module.http_json, cfg["base"], cfg["key"], cfg["research"],
                                      cfg["max_tokens"], cfg["send_temperature"])
    os.environ.setdefault("LLM_API_KEY", cfg["key"])
    os.environ.setdefault("LLM_BASE_URL", cfg["base"])
    return module


def selftest(cfg):
    import mv2_forecaster as mf
    install(mf, cfg)
    model = cfg["models"][0]
    reply = mf.llm_chat(model, "Reply with the single word OK.", cfg["base"], cfg["key"], 0.0, False, 120)
    ok = "ok" in (reply or "").strip().lower()
    print(f"selftest {'ok' if ok else 'FAILED'}: route=messages model={model_name(model)} "
          f"research={cfg['research']} reply={(reply or '').strip()[:40]!r}")
    return 0 if ok else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cfg = settings()
    if cfg["missing"]:
        print("anthropic_route: missing " + ", ".join(cfg["missing"]))
        return 2
    if argv[:1] == ["--selftest"]:
        return selftest(cfg)
    import mv2_forecaster as mf
    install(mf, cfg)
    sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "mv2_forecaster.py")] + argv
    params = [p for p in inspect.signature(mf.main).parameters.values()
              if p.default is inspect.Parameter.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    rc = mf.main(argv) if params else mf.main()
    return rc if isinstance(rc, int) else 0


if __name__ == "__main__":
    sys.exit(main())
