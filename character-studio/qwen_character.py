# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 KUMAVINI
"""Lets a local model fit a character to a drawing with the same tools other AIs get from mcp_server.py.

    python engines.py start
    python qwen_character.py boy --example silver --front boy.png --back boy_back.png --side boy_side.png [--steps 40]

Every step the model sees the task, what it did so far and the last two pictures, and answers with one tool call as JSON;
that works with any OpenAI-compatible server that reads images (QWEN_URL, QWEN_MODEL). The log goes next to the character."""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

import engines
import mcp_server as tools

ROOM = 36000                                                                   # characters of history that are kept
TASK = """You fit a 3D character to a drawing with tools. The character "{name}" is a copy of an example; its numbers do not fit the drawing yet.
Make the model look like the drawing: remove parts the drawing does not have, add missing ones, then sizes, hair, face, colours.
Answer with ONE JSON object and nothing else: {{"why": "one short sentence", "tool": "look", "args": {{"name": "{name}", "y0": 50, "y1": 300}}}}
When it cannot get better: {{"why": "...", "tool": "done", "args": {{}}}}. You have {steps} steps. read a part before you edit it. Several changes fit in one edit.

Tools:
{tools}

{guide}"""


def first_json(s: str):
    """The first complete JSON object in an answer."""
    i = s.find("{")
    while i >= 0:
        try: return json.JSONDecoder().raw_decode(s[i:])[0]
        except ValueError: i = s.find("{", i + 1)
    return None


def chat(messages, top=3000) -> str:
    url, model = engines.endpoint()
    body = {"model": model, "messages": messages, "max_tokens": top, "temperature": 0.2, "reasoning_effort": "low"}
    q = urllib.request.Request(url.rstrip("/") + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(q, timeout=900) as r: return json.loads(r.read())["choices"][0]["message"].get("content") or ""
    except urllib.error.HTTPError as err: raise RuntimeError(f"the model server says {err.code}: {err.read()[:400].decode(errors='replace')}")


def run(name: str, steps=40, say=print) -> dict:
    menu = "\n".join(f"{n}({', '.join(k + ('' if k in r else '?') for k in p)}): {d}" for n, d, p, r in tools.TOOLS if n not in ("list", "new", "export"))
    task = TASK.format(name=name, steps=steps, tools=menu, guide=tools.GUIDE); past = []; log = []; t0 = time.time(); bad = 0; end = "steps used up"

    def note(does, result): past.append((does, [c["text"] for c in result["content"] if c["type"] == "text"], [c for c in result["content"] if c["type"] == "image"]))
    first = {"name": name}; note(json.dumps({"tool": "look", "args": first}), tools.call("look", first))
    for i in range(1, steps + 1):
        keep, size = [], 0
        for p in reversed(past):                                               # newest first, as much as fits
            size += len(p[0]) + sum(map(len, p[1]))
            if keep and size > ROOM: break
            keep.append(p)
        keep.reverse(); shown = [id(p) for p in keep if p[2]][-2:]; m = [{"role": "user", "content": task}]
        for does, texts, pics in keep:
            m.append({"role": "assistant", "content": does}); c = [{"type": "text", "text": "\n".join(texts)[:9000]}]
            if id(pics) and any(id(p) in shown and p[2] is pics for p in keep): c += [{"type": "image_url", "image_url": {"url": f"data:{x['mimeType']};base64,{x['data']}"}} for x in pics]
            m.append({"role": "user", "content": c})
        m[-1]["content"].append({"type": "text", "text": f"Step {i} of {steps}. Next JSON:"}); t = time.time(); a = chat(m); think = time.time() - t; q = first_json(a)
        if not isinstance(q, dict) or not isinstance(q.get("tool"), str):
            bad += 1; note(a[:600] or "(nothing)", {"content": [{"type": "text", "text": "That was not one complete JSON object with tool and args."}]}); log.append({"step": i, "error": "no JSON", "answer": a[:300], "seconds": round(think, 1)}); say(f"{i}: no JSON")
            if bad >= 5: end = "gave no usable answers"; break
            continue
        if q["tool"] == "done": log.append({"step": i, "tool": "done", "why": q.get("why"), "seconds": round(think, 1)}); end = "the model was satisfied"; say(f"{i}: done, {q.get('why')}"); break
        args = q.get("args") if isinstance(q.get("args"), dict) else {}; args["name"] = name
        t = time.time(); r = tools.call(q["tool"], args) if q["tool"] in ("look", "colours", "read", "edit", "undo") else {"content": [{"type": "text", "text": f"no tool {q['tool']}"}], "isError": True}
        note(json.dumps(q, ensure_ascii=False), r); log.append({"step": i, "tool": q["tool"], "why": q.get("why"), "args": args, "error": r["content"][0]["text"][:300] if r.get("isError") else None, "seconds": round(think, 1), "tool_seconds": round(time.time() - t, 1)})
        say(f"{i}: {q['tool']} {str(q.get('why'))[:110]}" + (f"  -> {r['content'][0]['text'][:140]}" if r.get("isError") else ""))
    out = {"model": engines.endpoint()[1], "end": end, "seconds": round(time.time() - t0, 1), "steps": len(log), "edits": sum(x.get("tool") == "edit" and not x.get("error") for x in log), "refused": sum(bool(x.get("error")) for x in log), "log": log}
    (tools.folder(name, own=True) / "log.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf8"); return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("name"); a.add_argument("--example", default="silver"); a.add_argument("--steps", type=int, default=40)
    for v in ("front", "back", "side"): a.add_argument(f"--{v}")
    o = a.parse_args()
    if not (engines.ready(engines.endpoint()[0]) or {}).get("ready"): sys.exit("No local model is running: python engines.py start")
    if o.front:
        r = tools.call("new", {"name": o.name, "example": o.example, **{v: getattr(o, v) for v in ("front", "back", "side") if getattr(o, v)}})
        if r.get("isError"): sys.exit(r["content"][0]["text"])
    try: r = run(o.name, o.steps, lambda s: print(s, flush=True))
    except (tools.Problem, RuntimeError, OSError) as err: sys.exit(str(err))
    print(f"{r['end']}: {r['steps']} steps, {r['edits']} edits, {r['refused']} refused, {r['seconds']} s"); print(tools.call("export", {"name": o.name})["content"][0]["text"])


if __name__ == "__main__":
    main()
