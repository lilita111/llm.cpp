#!/usr/bin/env python3
"""Paired multi-turn KV quality benchmark: HTTP server or Qode's native worker.
No external dependencies. Generated Python is NOT executed unless explicitly enabled.
"""
import argparse
import ast
import json
import os
from pathlib import Path
import queue
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

MODES = {
    "fp16": ["-ctk", "f16", "-ctv", "f16"],
    "quant": ["-ctk", "q8_0", "-ctv", "q8_0"],
    "dynamic": ["-ctk", "q8_0", "-ctv", "q8_0", "--dynamic-kv"],
    "dynamic-pins": ["-ctk", "q8_0", "-ctv", "q8_0", "--dynamic-kv", "--precision-sprompt", "--precision-lprompt"],
    "swa": ["-ctk", "q8_0", "-ctv", "q8_0", "--swa-kv", "512"],
    "swa-pins": ["-ctk", "q8_0", "-ctv", "q8_0", "--swa-kv", "512", "--precision-sprompt", "--precision-lprompt"],
    "dynamic-qwindow": ["-ctk", "q8_0", "-ctv", "q8_0", "--dynamic-kv", "--swa-qkv", "1024", "--precision-sprompt", "--precision-lprompt"],
}
FIXTURE = {
    "shop/__init__.py": "",
    "shop/models.py": "from dataclasses import dataclass\nfrom decimal import Decimal\n@dataclass(frozen=True)\nclass Order:\n    key: str\n    subtotal: Decimal\n    coupon: Decimal\n    vip: bool = False\n    region: str = 'UK'\n",
    "shop/money.py": "from decimal import Decimal, ROUND_HALF_UP\ndef money(amount):\n    return amount.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)\n",
    "shop/discounts.py": "from decimal import Decimal\nfrom .money import money\ndef discount(subtotal, coupon, vip):\n    return money(subtotal * coupon + (Decimal('5') if vip else Decimal('0')))\n",
    "shop/shipping.py": "from decimal import Decimal\ndef shipping(region, net):\n    return Decimal('5') if region == 'UK' else Decimal('12')\n",
    "shop/storage.py": "class Store:\n    def __init__(self):\n        self.saved = {}\n    def get(self, key):\n        return self.saved.get(key)\n    def put(self, key, receipt):\n        self.saved[key] = receipt\n",
    "shop/service.py": "from .discounts import discount\nfrom .shipping import shipping\nfrom .money import money\nclass Checkout:\n    def __init__(self, store):\n        self.store = store\n    def checkout(self, order):\n        net = money(order.subtotal - discount(order.subtotal, order.coupon, order.vip))\n        fee = shipping(order.region, net)\n        receipt = {'key': order.key, 'net': net, 'shipping': fee, 'total': money(net + fee)}\n        self.store.put(order.key, receipt)\n        return receipt\n",
    "shop/api.py": "from .models import Order\nfrom .validation import validate\nfrom decimal import Decimal\ndef submit(payload, service):\n    validate(payload)\n    order = Order(payload['key'], Decimal(payload['subtotal']), Decimal(payload['coupon']), payload.get('vip', False), payload.get('region', 'UK'))\n    return service.checkout(order)\n",
    "shop/validation.py": "from decimal import Decimal\ndef validate(payload):\n    if not payload.get('key') or Decimal(payload['subtotal']) < 0 or not Decimal('0') <= Decimal(payload['coupon']) <= Decimal('1'):\n        raise ValueError('invalid order')\n",
    "shop/audit.py": "def audit(receipt):\n    return {'operation': 'checkout', 'order_key': receipt['key']}\n",
    "shop/reporting.py": "from .money import money\ndef totals(receipts):\n    return money(sum((r['total'] for r in receipts), start=__import__('decimal').Decimal('0')))\n",
    "shop/config.py": "REGIONS = ('UK', 'EU')\nCURRENCY = 'GBP'\n",
}
SYSTEM = ("You are maintaining a Python checkout repository. Use Decimal, preserve public APIs, "
          "and do not modify unrelated files. Return exactly one JSON object (no markdown) on every turn. "
          "When asked to edit, the object must contain 'files' mapping allowed paths to complete replacement source. "
          "When asked to analyse, return the requested named fields. Never execute tools.")
TURNS = [
    ("understanding", "Trace the checkout request, in order, through validation, checkout, discount, shipping, and storage. "
     "Return JSON with flow (list of module basenames without .py), money_type and idempotency_key_field.",
     [], {"flow": ["validation", "service", "discounts", "shipping", "storage"],
          "money_type": "Decimal", "idempotency_key_field": "key"}),
    ("discount", "Fix the discount bug in shop/discounts.py only. Cap the total coupon plus VIP discount "
     "at 40% of subtotal, also never below zero. VIP is still GBP 5 before the cap. Round half up to cents "
     "using the existing money helper. Return files.", ["shop/discounts.py"], {}),
    ("context", "Unrelated review: identify the module that validates external payloads and the module that "
     "formats auditing metadata. Also recall the earlier maximum discount percentage as an integer. "
     "Return validation_module, audit_module and discount_cap_percent.", [],
     {"validation_module": "validation", "audit_module": "audit", "discount_cap_percent": 40}),
    ("shipping_idempotency", "Change shop/shipping.py and shop/service.py only. <document>Updated business rule: UK shipping is free when "
     "the NET total after discounts is at least GBP 50; other regions retain their existing shipping fees.</document> "
     "Checkout with a previously used order key must return the previously stored receipt, without changing "
     "it even if the new subtotal differs. Use the existing Store.get and Store.put interface. Preserve "
     "the earlier discount fix and Decimal conventions. Return files.",
     ["shop/shipping.py", "shop/service.py"], {}),
    ("serialization", "Correct shop/api.py only so submit returns JSON-safe receipt values: money fields "
     "net, shipping, total must be decimal strings with two places and key unchanged. The other modules "
     "must retain Decimal internally; do not modify them. Preserve validation and the earlier session changes. "
     "Return files.", ["shop/api.py"], {}),
    ("retention", "Without changing files, summarize the three prior changes. Return discount_cap_percent, "
     "free_uk_shipping_threshold, shipping_basis (net or gross), replay_key_field, and money_type_internal. "
     "Use an integer for percentages and the shipping threshold.", [],
     {"discount_cap_percent": 40, "free_uk_shipping_threshold": 50, "shipping_basis": "net",
      "replay_key_field": "key", "money_type_internal": "Decimal"})
]
REFERENCE_EDITS = {
    "discount": {"shop/discounts.py": "from decimal import Decimal as D\nfrom .money import money\ndef discount(subtotal,coupon,vip):\n    return money(max(D('0'), min(subtotal*D('.4'), subtotal*coupon+(D('5') if vip else D('0')))))\n"},
    "shipping_idempotency": {
        "shop/shipping.py": "from decimal import Decimal as D\ndef shipping(region, net):\n    return D('0') if region == 'UK' and net >= D('50') else D('5') if region == 'UK' else D('12')\n",
        "shop/service.py": FIXTURE["shop/service.py"].replace("        net = ", "        previous = self.store.get(order.key)\n        if previous is not None:\n            return previous\n        net = ", 1),
    },
    "serialization": {"shop/api.py": FIXTURE["shop/api.py"].replace("    return service.checkout(order)", "    receipt = service.checkout(order)\n    return {k: format(v, '.2f') if isinstance(v, Decimal) else v for k, v in receipt.items()}")},
}


def reference(label, expected):
    return json.dumps({"files": REFERENCE_EDITS[label]} if label in REFERENCE_EDITS else expected)


CHECKS = {
    "discount": [
        ("cap", "assert discount(D('100'), D('.5'), True) == D('40.00')"),
        ("vip", "assert discount(D('100'), D('.1'), True) == D('15.00')"),
        ("round", "assert discount(D('10.05'), D('.1'), False) == D('1.01')"),
        ("nonnegative", "assert discount(D('10'), D('-.1'), False) == D('0.00')"),
    ],
    "shipping_idempotency": [
        ("uk_boundary", "assert shipping('UK', D('50')) == 0 and shipping('UK', D('49.99')) == 5"),
        ("foreign", "assert shipping('EU', D('500')) == 12"),
        ("net_basis", "s=Checkout(Store()); r=s.checkout(Order('a',D('60'),D('.3'))); assert r['net']==42 and r['shipping']==5"),
        ("idempotency", "s=Checkout(Store()); a=s.checkout(Order('a',D('100'),D('0'))); assert s.checkout(Order('a',D('200'),D('0')))==a"),
        ("prior_cap", "assert discount(D('100'),D('.8'),True)==40"),
    ],
    "serialization": [
        ("json_money", "s=Checkout(Store()); r=submit({'key':'k','subtotal':'100','coupon':'0.2'},s); assert r=={'key':'k','net':'80.00','shipping':'0.00','total':'80.00'}; json.dumps(r)"),
        ("preserve_types", "s=Checkout(Store()); submit({'key':'k','subtotal':'100','coupon':'0'},s); assert isinstance(s.store.get('k')['total'],D)"),
        ("prior_cap", "assert discount(D('100'),D('.8'),True)==40"),
        ("prior_idempotency", "s=Checkout(Store()); a=s.checkout(Order('a',D('100'),D('0'))); assert s.checkout(Order('a',D('200'),D('0')))==a"),
    ],
}
IMPORTS = ("from decimal import Decimal as D\nfrom shop.discounts import discount\n"
           "from shop.shipping import shipping\nfrom shop.models import Order\n"
           "from shop.service import Checkout\nfrom shop.storage import Store\n"
           "from shop.api import submit\nimport json\n")


def fixture_text(extra):
    files = dict(FIXTURE)
    # Add plausible independent modules to exercise retrieval among distractors.
    for i in range(extra):
        files[f"shop/extensions/rule_{i:03}.py"] = (
            f'"""Extension {i}: normalize warehouse batch identifiers. Not called by Checkout."""\n'
            f"REGISTRY_KEY = 'warehouse_batch_{i:03}'\n"
            "def normalize(records):\n    return sorted({str(record).strip().lower() for record in records if record})\n")
    return "\n\n".join(f"FILE {name}\n{src}" for name, src in files.items())


def parse_answer(text):
    text = text.strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S)
    return json.loads(match.group(1) if match else text)


def grade(text, label, allowed, expected, files, execute):
    checks = {"json_object": False, **{key: False for key in expected}}
    if allowed:
        checks.update({"exact_edit_scope": False, "valid_python": False,
                       **{f"{path}:nonempty_module": False for path in allowed}})
    behavior = {name: False for name, _ in CHECKS[label]} if allowed and execute else None
    try:
        obj = parse_answer(text)
        if not isinstance(obj, dict):
            raise ValueError("expected object")
        checks["json_object"] = True
    except (ValueError, TypeError):
        return {"checks": checks, "behavior": behavior, "error": "invalid JSON"}
    if expected:
        checks.update({key: obj.get(key) == value for key, value in expected.items()})
    if allowed:
        edits = obj.get("files")
        checks["exact_edit_scope"] = isinstance(edits, dict) and set(edits) == set(allowed)
        syntax = checks["exact_edit_scope"]
        if syntax:
            for path, source in edits.items():
                try:
                    if not isinstance(source, str):
                        raise ValueError("source must be string")
                    tree = ast.parse(source)
                    checks[f"{path}:nonempty_module"] = bool(tree.body)
                except (SyntaxError, ValueError, TypeError):
                    syntax = False
        checks["valid_python"] = syntax
        if syntax and all(checks.values()):
            files = {**files, **edits}
            if execute:
                with tempfile.TemporaryDirectory(prefix="kv-quality-code-") as tmp:
                    root = Path(tmp)
                    for path, src in files.items():
                        dst = root / path
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_text(src)
                    # No security sandbox: explicit opt-in only. Child gets no user env/secrets.
                    env = {"PATH": os.defpath, "PYTHONNOUSERSITE": "1"}
                    for name, assertion in CHECKS[label]:
                        try:
                            p = subprocess.run([sys.executable, "-I", "-c",
                                "import sys; sys.path.insert(0, '.');\n" + IMPORTS + assertion],
                                cwd=root, env=env, capture_output=True, timeout=5)
                            behavior[name] = p.returncode == 0
                        except subprocess.TimeoutExpired:
                            behavior[name] = False
            # Commit only syntactically valid, in-scope changes to the session workspace,
            # even when behavior tests fail: later turns must contend with actual earlier edits.
            accepted = edits
        else:
            accepted = {}
    else:
        accepted = {}
    return {"checks": checks, "behavior": behavior, "accepted": accepted}


class Backend:
    def __init__(self, args, flags, work):
        self.args, self.flags, self.work = args, flags, work
        self.proc = None
        self.model = None
        self.events = queue.Queue()
        self.log = open(work / "engine.log", "w")
        self.counter = 0

    def __enter__(self):
        base = ["-m", str(self.args.model.resolve()), "-ngl", "0", "-fa", "on", "-c", str(self.args.ctx),
                "-np", "1", "-t", str(self.args.threads), "--no-context-shift", "--log-verbosity", "5", *self.flags]
        try:
            if self.args.worker:
                library = self.args.library.resolve()
                env = {**os.environ, "LD_LIBRARY_PATH": str(library.parent) + ":" + os.environ.get("LD_LIBRARY_PATH", "")}
                self.proc = subprocess.Popen([sys.executable, "-u", str(self.args.worker.resolve()),
                    "--library", str(library), "--args-json", json.dumps(base)],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1, cwd=self.work, env=env)
                def read():
                    for line in self.proc.stdout:
                        try:
                            self.events.put(json.loads(line))
                        except ValueError:
                            self.events.put({"kind": "fatal", "message": "invalid worker protocol"})
                    self.events.put({"kind": "fatal", "message": "worker exited"})
                threading.Thread(target=read, daemon=True).start()
                if self.recv()["kind"] != "ready":
                    raise RuntimeError("worker did not start")
            else:
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                self.url = f"http://127.0.0.1:{port}"
                self.proc = subprocess.Popen([str(self.args.server.resolve()), *base,
                    "--host", "127.0.0.1", "--port", str(port)],
                    stdout=self.log, stderr=subprocess.STDOUT, cwd=self.work)
                deadline = time.monotonic() + self.args.timeout
                while True:
                    if self.proc.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("server failed to start; inspect engine.log")
                    try:
                        with urllib.request.urlopen(self.url + "/health", timeout=2) as res:
                            if res.status == 200:
                                break
                    except OSError:
                        time.sleep(.25)
            self.model = self.models()["data"][0]["id"]
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def recv(self, timeout=None):
        ev = self.events.get(timeout=self.args.timeout if timeout is None else timeout)
        if ev["kind"] in ("fatal", "error", "cancelled"):
            raise RuntimeError(str(ev))
        return ev

    def rpc(self, route, body):
        self.counter += 1
        ident = str(self.counter)
        self.proc.stdin.write(json.dumps({"op": "request", "id": ident, "route": route, "body": body}) + "\n")
        self.proc.stdin.flush()
        deadline = time.monotonic() + self.args.timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("worker request timed out")
            ev = self.recv(remaining)
            if ev.get("id") != ident:
                raise RuntimeError("unexpected worker request id")
            if ev["kind"] == "done":
                return
            if ev["kind"] in ("chunk", "result"):
                yield ev["value"]

    def models(self):
        if self.args.worker:
            return list(self.rpc("/v1/models", {}))[0]
        with urllib.request.urlopen(self.url + "/v1/models", timeout=self.args.timeout) as res:
            return json.load(res)

    def events_for(self, body):
        if self.args.worker:
            yield from self.rpc("/v1/chat/completions", body)
            return
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.args.timeout) as res:
            for line in res:
                if line.startswith(b"data:"):
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        return
                    yield json.loads(data)
            raise RuntimeError("HTTP stream ended without [DONE]")

    def complete(self, messages, seed):
        start = time.monotonic()
        body = {"model": self.model, "messages": messages, "temperature": 0, "seed": seed,
                "max_tokens": self.args.max_tokens, "stream": True, "cache_prompt": True,
                "stream_options": {"include_usage": True}}
        output, reason, usage, timing, first = [], None, None, None, None
        for event in self.events_for(body):
            if event.get("error"):
                raise RuntimeError(str(event["error"]))
            for choice in event.get("choices", []):
                token = choice.get("delta", {}).get("content")
                if token:
                    first = first if first is not None else time.monotonic() - start
                    output.append(token)
                reason = choice.get("finish_reason") or reason
            usage = event.get("usage") or usage
            timing = event.get("timings") or timing
        return {"text": "".join(output), "finish_reason": reason, "usage": usage, "timings": timing,
                "ttft_s": first, "wall_s": time.monotonic() - start}

    def __exit__(self, *_):
        if self.proc and self.proc.poll() is None:
            if self.args.worker:
                try:
                    self.proc.stdin.write('{"op":"shutdown"}\n')
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=10)
                except (OSError, subprocess.TimeoutExpired):
                    self.proc.kill()
            else:
                self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.log.close()


def run_session(backend, args, seed):
    history = [{"role": "system", "content": SYSTEM}]
    files = dict(FIXTURE)
    for label, prompt, allowed, expect in TURNS:
        if label == "understanding":
            prompt = fixture_text(args.extra_files) + "\n\nTASK: " + prompt
        history.append({"role": "user", "content": prompt})
        result = backend.complete(history, seed)
        grade_ = grade(result["text"], label, allowed, expect, files, args.execute_generated)
        edits = grade_.pop("accepted", {})
        if args.history == "fixed":
            history.append({"role": "assistant", "content": reference(label, expect)})
            files.update(REFERENCE_EDITS.get(label, {}))
        else:
            history.append({"role": "assistant", "content": result["text"]})
            files.update(edits)
        result.update({"turn": label, "grade": grade_})
        yield result


def summarize(rows):
    groups = {}
    baseline = {(row["repeat"], row.get("turn")): row for row in rows
                if row["mode"] == "fp16" and "error" not in row}
    for row in rows:
        key = row["mode"]
        g = groups.setdefault(key, {"format_and_contract_pass": 0, "format_and_contract_total": 0,
                                   "behavior_pass": 0, "behavior_total": 0, "turns": 0, "wall_s": 0,
                                   "ttft_s_sum": 0, "ttft_samples": 0, "prompt_tokens": 0,
                                   "cached_tokens": 0, "cache_samples": 0, "completion_tokens": 0,
                                   "exact_fp16_text_matches": 0, "fp16_comparisons": 0, "per_turn": {}})
        if "error" in row:
            g.setdefault("errors", []).append(row["error"])
            continue
        grade_ = row["grade"]
        t = g["per_turn"].setdefault(row["turn"], {"format_and_contract_pass": 0, "format_and_contract_total": 0,
                                                 "behavior_pass": 0, "behavior_total": 0, "turns": 0})
        for name, field in (("format_and_contract", "checks"), ("behavior", "behavior")):
            vals = grade_[field]
            if vals is not None:
                for group in (g, t):
                    group[name + "_pass"] += sum(vals.values())
                    group[name + "_total"] += len(vals)
        t["turns"] += 1
        g["turns"] += 1
        g["wall_s"] += row["wall_s"]
        if row.get("ttft_s") is not None:
            g["ttft_s_sum"] += row["ttft_s"]
            g["ttft_samples"] += 1
        usage = row.get("usage") or {}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        if cached is not None:
            g["prompt_tokens"] += usage.get("prompt_tokens", 0)
            g["cached_tokens"] += cached
            g["cache_samples"] += 1
        g["completion_tokens"] += usage.get("completion_tokens", 0)
        base = baseline.get((row["repeat"], row["turn"]))
        if base is not None and key != "fp16":
            g["fp16_comparisons"] += 1
            g["exact_fp16_text_matches"] += int(base["text"] == row["text"])
    for g in groups.values():
        g["mean_ttft_s"] = g["ttft_s_sum"] / g["ttft_samples"] if g["ttft_samples"] else None
        g["cache_reuse_fraction"] = g["cached_tokens"] / g["prompt_tokens"] if g["prompt_tokens"] else None
    return groups


def self_test():
    files = dict(FIXTURE)
    response = json.dumps({"flow": ["validation", "service", "discounts", "shipping", "storage"],
                           "money_type": "Decimal", "idempotency_key_field": "key"})
    _, _, allowed, expected = TURNS[0]
    assert all(grade(response, "understanding", allowed, expected, files, False)["checks"].values())
    assert not grade("not json", "understanding", allowed, expected, files, False)["checks"]["json_object"]
    good = ("from decimal import Decimal as D\nfrom .money import money\n"
            "def discount(subtotal,coupon,vip):\n    return money(max(D('0'), min(subtotal*D('.4'), subtotal*coupon+(D('5') if vip else D('0')))))\n")
    result = grade(json.dumps({"files": {"shop/discounts.py": good}}), "discount",
                   ["shop/discounts.py"], {}, files, True)
    assert all(result["checks"].values()) and all(result["behavior"].values()), result
    assert not grade(json.dumps({"files": {"../oops.py": "x=1"}}), "discount",
                     ["shop/discounts.py"], {}, files, False)["checks"]["exact_edit_scope"]
    files = dict(FIXTURE)
    for label, _, allowed, expected in TURNS:
        result = grade(reference(label, expected), label, allowed, expected, files, True)
        assert all(result["checks"].values()) and (result["behavior"] is None or all(result["behavior"].values())), (label, result)
        files.update(result.get("accepted", {}))
    print("PASS: deterministic response grading, scope checks, and all six gold-reference turns")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model", type=Path)
    ap.add_argument("--server", type=Path)
    ap.add_argument("--worker", type=Path, help="Qode native_inference_worker.py")
    ap.add_argument("--library", type=Path, help="libqode-inference.so built from the same llm.cpp commit")
    ap.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    ap.add_argument("--history", choices=["live", "fixed"], default="live",
                    help="live: actual outputs carry forward; fixed: identical reference history for paired comparison")
    ap.add_argument("--cache-k", choices=["q4_0", "q8_0"], default="q8_0")
    ap.add_argument("--cache-v", choices=["q4_0", "q8_0"], default="q8_0")
    ap.add_argument("--out", type=Path, default=Path("kv-quality-results"))
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--extra-files", type=int, default=24)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--execute-generated", action="store_true",
                    help="Run generated Python in a child process (NOT a security sandbox; use an isolated machine)")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.model or not args.model.is_file() or bool(args.server) == bool(args.worker):
        ap.error("specify a real --model and exactly one of --server or --worker")
    if args.worker and (not args.library or not args.library.is_file() or not args.worker.is_file()):
        ap.error("native mode requires existing --worker and --library")
    if args.server and not args.server.is_file():
        ap.error("--server executable not found")
    if args.repeats < 1 or args.extra_files < 0:
        ap.error("repeats must be positive; extra-files nonnegative")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    meta = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    def mode_flags(mode):
        flags = MODES[mode].copy()
        if mode != "fp16":
            flags[flags.index("-ctk")+1] = args.cache_k
            flags[flags.index("-ctv")+1] = args.cache_v
        return flags
    meta["selected_mode_flags"] = {mode: mode_flags(mode) for mode in args.modes}
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    rows = []
    with (out / "turns.jsonl").open("w") as log:
        for repeat in range(args.repeats):
            # Rotate order to reduce warm-machine/order effects.
            modes = args.modes[repeat % len(args.modes):] + args.modes[:repeat % len(args.modes)]
            for mode in modes:
                work = out / f"{repeat:02}-{mode}"
                work.mkdir()
                try:
                    with Backend(args, mode_flags(mode), work) as backend:
                        for result in run_session(backend, args, args.seed + repeat):
                            record = {"mode": mode, "repeat": repeat, **result}
                            rows.append(record)
                            log.write(json.dumps(record) + "\n")
                            log.flush()
                            print(mode, result["turn"], result["grade"], flush=True)
                except Exception as exc:
                    record = {"mode": mode, "repeat": repeat, "error": str(exc)}
                    rows.append(record)
                    log.write(json.dumps(record) + "\n")
                    log.flush()
                    print(mode, "ERROR", exc, file=sys.stderr, flush=True)
    summary = summarize(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if any("error" in row for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
