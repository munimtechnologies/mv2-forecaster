# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
import io
import json
import types
import unittest
import urllib.error

import anthropic_route as ar


class FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
        return False


def fake_opener(record, reply=None, error=None):
    def opener(req, timeout=None):
        record.append({"url": req.full_url, "headers": {k.lower(): v for k, v in req.header_items()},
                       "body": json.loads(req.data.decode("utf-8")), "timeout": timeout,
                       "method": req.get_method()})
        if error:
            raise error
        data = reply if reply is not None else {"content": [{"type": "text", "text": "OK"}]}
        return FakeResp(json.dumps(data).encode("utf-8"))
    return opener


class TestUrl(unittest.TestCase):
    def test_messages_url(self):
        self.assertEqual(ar.messages_url("https://g.example"), "https://g.example/v1/messages")
        self.assertEqual(ar.messages_url("https://g.example/"), "https://g.example/v1/messages")
        self.assertEqual(ar.messages_url("https://g.example/v1"), "https://g.example/v1/messages")
        self.assertEqual(ar.messages_url("https://g.example/v1/messages"), "https://g.example/v1/messages")
        with self.assertRaises(ValueError):
            ar.messages_url("  ")

    def test_model_name(self):
        self.assertEqual(ar.model_name("anthropic/claude-x"), "claude-x")
        self.assertEqual(ar.model_name("claude-x"), "claude-x")


class TestTranslate(unittest.TestCase):
    def test_body(self):
        body = {"model": "anthropic/claude-x", "temperature": 1.4, "plugins": [{"id": "web"}],
                "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}]}
        out = ar.to_messages_body(body, 1000)
        self.assertEqual(out["model"], "claude-x")
        self.assertEqual(out["max_tokens"], 1000)
        self.assertEqual(out["system"], "S")
        self.assertEqual(out["messages"], [{"role": "user", "content": "Q"}])
        self.assertEqual(out["temperature"], 1.0)
        self.assertNotIn("plugins", out)

    def test_body_no_temperature(self):
        out = ar.to_messages_body({"model": "m", "temperature": 0.4,
                                   "messages": [{"role": "user", "content": "Q"}]}, 10, False)
        self.assertNotIn("temperature", out)
        self.assertNotIn("system", out)

    def test_response(self):
        resp = {"content": [{"type": "thinking", "thinking": "x"}, {"type": "text", "text": "A"},
                            {"type": "text", "text": "B"}]}
        self.assertEqual(ar.from_messages_response(resp)["choices"][0]["message"]["content"], "AB")
        self.assertEqual(ar.from_messages_response({})["choices"][0]["message"]["content"], "")


class TestHttpJson(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def original(method, url, *args, **kwargs):
            self.calls.append((method, url, args, kwargs))
            return {"passthrough": True}
        self.original = original

    def test_chat_call_routed(self):
        rec = []
        hj = ar.make_http_json(self.original, "https://g.example", "k123", opener=fake_opener(rec))
        out = hj("POST", "https://g.example/chat/completions",
                 body={"model": "claude-x", "temperature": 0.2,
                       "messages": [{"role": "user", "content": "hi"}]},
                 headers={"Authorization": "Bearer k123"}, timeout=77)
        self.assertEqual(out["choices"][0]["message"]["content"], "OK")
        self.assertEqual(self.calls, [])
        self.assertEqual(rec[0]["url"], "https://g.example/v1/messages")
        self.assertEqual(rec[0]["method"], "POST")
        self.assertEqual(rec[0]["timeout"], 77)
        self.assertEqual(rec[0]["headers"]["x-api-key"], "k123")
        self.assertEqual(rec[0]["headers"]["anthropic-version"], ar.ANTHROPIC_VERSION)
        self.assertEqual(rec[0]["body"]["messages"], [{"role": "user", "content": "hi"}])

    def test_positional_body(self):
        rec = []
        hj = ar.make_http_json(self.original, "https://g.example/v1", "k", opener=fake_opener(rec))
        hj("POST", "https://x/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "q"}]})
        self.assertEqual(rec[0]["body"]["model"], "m")

    def test_other_calls_pass_through(self):
        rec = []
        hj = ar.make_http_json(self.original, "https://g.example", "k", opener=fake_opener(rec))
        out = hj("GET", "https://www.metaculus.com/api/posts/1/", headers={"a": "b"})
        self.assertEqual(out, {"passthrough": True})
        self.assertEqual(rec, [])
        self.assertEqual(self.calls[0][0], "GET")
        hj("POST", "https://www.metaculus.com/api/questions/forecast/", body=[1])
        self.assertEqual(len(self.calls), 2)

    def test_research_off(self):
        rec = []
        hj = ar.make_http_json(self.original, "https://g.example", "k", research="off", opener=fake_opener(rec))
        out = hj("POST", "https://g/chat/completions",
                 body={"model": "m", "plugins": [{"id": "web"}], "messages": [{"role": "user", "content": "q"}]})
        self.assertEqual(out["choices"][0]["message"]["content"], "")
        self.assertEqual(rec, [])
        hj("POST", "https://g/chat/completions", body={"model": "m", "messages": [{"role": "user", "content": "q"}]})
        self.assertEqual(len(rec), 1)

    def test_research_model_drops_plugin(self):
        rec = []
        hj = ar.make_http_json(self.original, "https://g.example", "k", opener=fake_opener(rec))
        hj("POST", "https://g/chat/completions",
           body={"model": "m", "plugins": [{"id": "web"}], "messages": [{"role": "user", "content": "q"}]})
        self.assertNotIn("plugins", rec[0]["body"])

    def test_http_error_hides_key(self):
        err = urllib.error.HTTPError("https://g.example/v1/messages", 404, "nf", {}, io.BytesIO(b"no route"))
        hj = ar.make_http_json(self.original, "https://g.example", "secretkey", opener=fake_opener([], error=err))
        with self.assertRaises(RuntimeError) as cm:
            hj("POST", "https://g/chat/completions", body={"model": "m", "messages": []})
        self.assertIn("HTTP 404", str(cm.exception))
        self.assertNotIn("secretkey", str(cm.exception))


class TestSettingsInstall(unittest.TestCase):
    def test_settings(self):
        cfg = ar.settings({"ANTHROPIC_API_KEY": "k", "ANTHROPIC_BASE_URL": "https://g",
                           "FORECAST_MODELS": "a, b", "FORECASTER_RESEARCH": "OFF",
                           "FORECASTER_NO_TEMPERATURE": "1"})
        self.assertEqual(cfg["missing"], [])
        self.assertEqual(cfg["models"], ["a", "b"])
        self.assertEqual(cfg["research"], "off")
        self.assertFalse(cfg["send_temperature"])
        self.assertEqual(cfg["max_tokens"], 4096)

    def test_settings_missing(self):
        cfg = ar.settings({})
        self.assertEqual(len(cfg["missing"]), 3)
        self.assertEqual(ar.settings({"FORECASTER_RESEARCH": "web", "LLM_API_KEY": "k",
                                      "LLM_BASE_URL": "u", "FORECAST_MODELS": "m"})["research"], "model")

    def test_install_patches_global(self):
        rec = []
        mod = types.SimpleNamespace(http_json=lambda *a, **k: {"orig": True})
        cfg = ar.settings({"ANTHROPIC_API_KEY": "k", "ANTHROPIC_BASE_URL": "https://g", "FORECAST_MODELS": "m"})
        ar.install(mod, cfg)
        self.assertEqual(mod.http_json("GET", "https://www.metaculus.com/api/posts/"), {"orig": True})
        orig_urlopen = ar.urllib.request.urlopen
        ar.urllib.request.urlopen = fake_opener(rec)
        try:
            mod2 = types.SimpleNamespace(http_json=lambda *a, **k: {"orig": True})
            ar.install(mod2, cfg)
        finally:
            ar.urllib.request.urlopen = orig_urlopen
        # opener is bound at install time
        out = mod2.http_json("POST", "https://g/chat/completions",
                             body={"model": "m", "messages": [{"role": "user", "content": "q"}]})
        self.assertEqual(out["choices"][0]["message"]["content"], "OK")
        self.assertEqual(len(rec), 1)

    def test_main_reports_missing(self):
        import os
        saved = {k: os.environ.pop(k) for k in list(os.environ)
                 if k in ("ANTHROPIC_API_KEY", "LLM_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_API_BASE",
                          "LLM_BASE_URL", "FORECAST_MODELS")}
        try:
            self.assertEqual(ar.main(["--selftest"]), 2)
        finally:
            os.environ.update(saved)


if __name__ == "__main__":
    unittest.main()
