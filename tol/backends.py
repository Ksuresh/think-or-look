"""Model backends.

* openai : any OpenAI-compatible chat endpoint (vLLM, SGLang, LMDeploy). Recommended:
           `vllm serve Qwen/Qwen3-VL-8B-Instruct` etc. N candidates are requested with `n`.
* hf     : local transformers generation (slower; fallback when no server is available).
* mock   : random answers for pipeline tests ONLY. Results produced with it are tagged
           backend=mock and are refused by the analysis scripts unless --allow-mock is set.
"""
from __future__ import annotations

import base64
import io
import random
import re
import time

from PIL import Image


def _b64(path: str) -> str:
    with open(path, "rb") as fh:
        return "data:image/png;base64," + base64.b64encode(fh.read()).decode()


THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)


def split_thinking(text: str) -> tuple[str, str]:
    """Return (reasoning, answer). Handles '<think>..</think>' and a dangling '</think>'."""
    if text is None:
        return "", ""
    m = THINK_RE.search(text)
    if m:
        return m.group(1).strip(), THINK_RE.sub("", text).strip()
    if "</think>" in text:
        a, b = text.split("</think>", 1)
        return a.replace("<think>", "").strip(), b.strip()
    return "", text.strip()


class OpenAIBackend:
    def __init__(self, model_id: str, base_url: str = "http://localhost:8000/v1", api_key: str = "EMPTY",
                 timeout: float = 600.0, extra_body: dict | None = None):
        import requests  # noqa: F401
        self.model_id, self.base_url, self.api_key, self.timeout = model_id, base_url.rstrip("/"), api_key, timeout
        self.extra_body = extra_body or {}

    def generate(self, system, user_text, images, n, temperature, max_tokens, seed=None, **_):
        import requests
        content = [{"type": "image_url", "image_url": {"url": _b64(p)}} for p in images]
        content.append({"type": "text", "text": user_text})
        body = dict(model=self.model_id, n=n, temperature=temperature, max_tokens=max_tokens,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": content}])
        if seed is not None:
            body["seed"] = seed
        body.update(self.extra_body)
        js, err = None, None
        for attempt in range(4):                     # transient server errors: retry with backoff
            t0 = time.perf_counter()
            try:
                r = requests.post(f"{self.base_url}/chat/completions", json=body, timeout=self.timeout,
                                  headers={"Authorization": f"Bearer {self.api_key}"})
                latency = time.perf_counter() - t0
                if r.status_code in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                r.raise_for_status()
                js = r.json()
                break
            except (requests.ConnectionError, requests.Timeout, RuntimeError) as e:
                err = e
                time.sleep(5 * 2 ** attempt)
        if js is None:
            raise RuntimeError(f"request failed after retries: {err}")
        answers, reasonings = [], []
        for ch in js["choices"]:
            msg = ch["message"]
            rsn = msg.get("reasoning_content") or msg.get("reasoning") or ""
            r2, ans = split_thinking(msg.get("content") or "")
            answers.append(ans)
            reasonings.append((rsn + "\n" + r2).strip())
        u = js.get("usage", {})
        return dict(answers=answers, reasonings=reasonings, latency_s=latency,
                    completion_tokens=u.get("completion_tokens"), prompt_tokens=u.get("prompt_tokens"))


class HFBackend:
    def __init__(self, model_id: str, dtype: str = "bfloat16", device_map: str = "auto"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=getattr(torch, dtype),
                                                                 device_map=device_map)
        self.model.eval()

    def generate(self, system, user_text, images, n, temperature, max_tokens, seed=None, **_):
        torch = self.torch
        content = [{"type": "image", "image": Image.open(p).convert("RGB")} for p in images]
        content.append({"type": "text", "text": user_text})
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}, {"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                                    return_dict=True, return_tensors="pt").to(self.model.device)
        if seed is not None:
            torch.manual_seed(seed)
        gen = dict(max_new_tokens=max_tokens, num_return_sequences=n)
        gen.update(dict(do_sample=True, temperature=temperature) if temperature > 0 else dict(do_sample=False))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(**inputs, **gen)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latency = time.perf_counter() - t0
        plen = inputs["input_ids"].shape[1]
        texts = self.processor.batch_decode(out[:, plen:], skip_special_tokens=False)
        texts = [t.replace("<|im_end|>", "").replace("<|endoftext|>", "") for t in texts]
        pairs = [split_thinking(t) for t in texts]
        ntok = int(sum((row != self.processor.tokenizer.pad_token_id).sum() for row in out[:, plen:]))
        return dict(answers=[a for _, a in pairs], reasonings=[r for r, _ in pairs], latency_s=latency,
                    completion_tokens=ntok, prompt_tokens=int(plen))


class MockBackend:
    """Pipeline test double. Not a model; never use for reported results."""
    is_mock = True

    def __init__(self, p_correct: float = 0.7, latency_per_token: float = 0.01, **_):
        self.p, self.lpt = p_correct, latency_per_token

    def generate(self, system, user_text, images, n, temperature, max_tokens, seed=None, oracle=None,
                 reasoning="direct", **_):
        rng = random.Random(seed)
        answers = []
        p = self.p + (0.1 if reasoning != "direct" else 0.0)
        for _ in range(n):
            tags = oracle["visible_tags"] if oracle else [1]
            if oracle and not oracle["target_visible"] and oracle["correct_action"] == "pick":
                ev = "missing"
                act, tgt = ("abstain", None) if rng.random() < 0.5 else ("pick", rng.choice(tags))
            elif oracle and rng.random() < p:
                ev = "sufficient"
                act, tgt = oracle["correct_action"], oracle["target"]
            else:
                ev = rng.choice(["sufficient", "ambiguous"])
                act, tgt = ("pick", rng.choice(tags)) if rng.random() < 0.8 else ("abstain", None)
            answers.append(f'{{"action": "{act}", "target": {tgt if tgt is not None else "null"}, '
                           f'"confidence": {rng.uniform(0.5, 1.0):.2f}, "evidence": "{ev}"}}')
        per_call = {"direct": 15, "cot": 150, "think": 600}.get(reasoning, 15)
        toks = n * per_call
        return dict(answers=answers, reasonings=[""] * n, latency_s=0.3 + self.lpt * per_call * (1 + 0.1 * (n - 1)),
                    completion_tokens=toks, prompt_tokens=1000 * len(images))


class CachedBackend:
    """Disk cache of model calls keyed by the full request (model, prompts, image content, n, temperature,
    max_tokens, seed). Identical requests made by different policies are served once. Latency for the
    simulated clock comes from the latency model, so a cache hit does not distort time."""

    def __init__(self, inner, cache_path, model_id: str):
        import json as _json
        import threading
        from pathlib import Path as _P
        self.inner, self.model_id, self.path = inner, model_id, _P(cache_path)
        self.lock, self.d, self.hits, self.misses = threading.Lock(), {}, 0, 0
        self.is_mock = getattr(inner, "is_mock", False)
        if self.path.exists():
            for line in self.path.open():
                try:
                    r = _json.loads(line)
                except Exception:
                    continue
                self.d[r["k"]] = r["v"]

    def generate(self, system, user_text, images, n, temperature, max_tokens, seed=None, image_hashes=None, **kw):
        import hashlib
        import json as _json
        k = hashlib.sha256(_json.dumps([self.model_id, system, user_text, image_hashes or images, n, temperature,
                                        max_tokens, seed, kw.get("reasoning")]).encode()).hexdigest()
        if k in self.d:
            self.hits += 1
            out = dict(self.d[k]); out["cache_hit"] = True; out["cache_key"] = k     # v8.7.0: E4 evidence check
            return out
        out = self.inner.generate(system, user_text, images, n, temperature, max_tokens, seed=seed, **kw)
        with self.lock:
            self.misses += 1
            self.d[k] = out
            with self.path.open("a") as fh:
                fh.write(_json.dumps({"k": k, "v": out}) + "\n")
        out = dict(out); out["cache_hit"] = False; out["cache_key"] = k
        return out


def make_backend(kind: str, **kw):
    return {"openai": OpenAIBackend, "hf": HFBackend, "mock": MockBackend}[kind](**kw)
