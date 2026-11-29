"""Start a vLLM OpenAI server for one model on Kaggle 2x T4, trying fallback flag sets until a real
image request returns a non-empty answer. Writes <out>/serve_info.json (which flags worked).

    python kaggle/serve.py MODEL_ID [--port 8000] [--max-model-len 8192] [--trust-remote-code]
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import requests

BASE = ["--dtype", "half", "--tensor-parallel-size", "2", "--gpu-memory-utilization", "0.80",
        "--limit-mm-per-prompt", '{"image": 2}', "--max-num-seqs", "32", "--disable-log-requests"]
# tried in order; T4 = SM75 (no bf16, no FlashAttention-2): each step removes one SM80-only path
ATTEMPTS = [
    ("default", [], {}),
    ("sdpa_vision", ["--mm-encoder-attn-backend", "TORCH_SDPA"], {}),
    ("triton_attn", ["--mm-encoder-attn-backend", "TORCH_SDPA"], {"VLLM_ATTENTION_BACKEND": "TRITON_ATTN"}),
    ("triton_eager", ["--mm-encoder-attn-backend", "TORCH_SDPA", "--enforce-eager"],
     {"VLLM_ATTENTION_BACKEND": "TRITON_ATTN"}),
    ("xformers_eager", ["--enforce-eager"], {"VLLM_ATTENTION_BACKEND": "XFORMERS"}),
]


def test_image_b64():
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (448, 448), "white")
    d = ImageDraw.Draw(im)
    d.ellipse((150, 150, 300, 300), fill="red")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def probe(port, model):
    body = dict(model=model, max_tokens=24, temperature=0,
                messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": test_image_b64()}},
                                                       {"type": "text", "text": "What colour is the circle? One word."}]}])
    r = requests.post(f"http://localhost:{port}/v1/chat/completions", json=body, timeout=300)
    r.raise_for_status()
    txt = (r.json()["choices"][0]["message"].get("content") or "").strip()
    return txt


def start(model, port, mml, trust, extra, env_extra, log):
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", model, "--port", str(port),
           "--max-model-len", str(mml)] + BASE + extra + (["--trust-remote-code"] if trust else [])
    env = dict(os.environ, **env_extra)
    fh = open(log, "w")
    print("$", " ".join(cmd), env_extra, flush=True)
    return subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid)


def wait_ready(p, port, timeout=1500):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if p.poll() is not None:
            return False
        try:
            if requests.get(f"http://localhost:{port}/v1/models", timeout=5).ok:
                return True
        except requests.RequestException:
            pass
        time.sleep(10)
    return False


def stop(p):
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        p.wait(60)
    except Exception:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception:
            pass
    time.sleep(10)


def serve(model, port=8000, mml=8192, trust=False, out="/kaggle/working"):
    Path(out).mkdir(parents=True, exist_ok=True)
    for name, extra, env_extra in ATTEMPTS:
        log = Path(out) / f"vllm_{model.split('/')[-1]}_{name}.log"
        p = start(model, port, mml, trust, extra, env_extra, log)
        ok = wait_ready(p, port)
        ans = ""
        if ok:
            try:
                ans = probe(port, model)
            except Exception as e:
                ans = f"ERROR {e}"
        good = ok and ans and not ans.startswith("ERROR") and "red" in ans.lower()
        print(f"[serve] {model} attempt={name} ready={ok} answer={ans!r} -> {'OK' if good else 'FAIL'}", flush=True)
        if good:
            info = dict(model=model, attempt=name, flags=extra, env=env_extra, pid=p.pid, answer=ans)
            (Path(out) / "serve_info.json").write_text(json.dumps(info, indent=1))
            return p, info
        stop(p)
        print(open(log).read()[-3000:], flush=True)
    raise SystemExit(f"[serve] no working vLLM configuration for {model} on this GPU; see logs in {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--trust-remote-code", action="store_true")
    a = ap.parse_args()
    p, info = serve(a.model, a.port, a.max_model_len, a.trust_remote_code)
    print(json.dumps(info))
    p.wait()
