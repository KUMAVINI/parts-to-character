# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 KUMAVINI
"""Pictures of GLB files as a normal viewer (three.js) shows them, taken with an installed Chrome, Edge or Chromium.
Unlike render.py this shows the materials: textures, see-through layers, outlines."""
from __future__ import annotations

import asyncio
import base64
import http.server
import io
import json
import os
import shutil
import subprocess
import tempfile
import threading
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

HTML = """<!doctype html><script type=importmap>{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js","three/addons/":"https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}</script>
<body style="margin:0"><script type=module>
import * as T from 'three';import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const r=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});r.setSize(700,700);document.body.append(r.domElement);
window.go=async(url,clay,yaw,cy,h)=>{const s=new T.Scene();s.background=new T.Color(clay?0x3a3a3a:0x8a8f98);const g=await new GLTFLoader().loadAsync(url);s.add(g.scene);
if(clay){const m=new T.MeshStandardMaterial({color:0xd8d8d8,roughness:.75,side:T.DoubleSide});g.scene.traverse(o=>{if(o.isMesh){if(o.material.transparent||/_line$/.test(o.name))o.visible=false;o.material=m}})}
else s.add(new T.AmbientLight(0xffffff,1.3));
s.add(new T.HemisphereLight(0xffffff,0x555555,1.2));const d=new T.DirectionalLight(0xffffff,clay?2:1);const a=yaw*Math.PI/180;d.position.set(Math.sin(a-.6),1.1,Math.cos(a-.6));s.add(d);
const c=new T.PerspectiveCamera(3,1,.5,80),R=h/2/Math.tan(1.5*Math.PI/180);c.position.set(Math.sin(a)*R,cy,Math.cos(a)*R);c.lookAt(0,cy,0);r.render(s,c);return r.domElement.toDataURL('image/png')};window.ready=1;
</script>"""


def browser() -> str:
    for n in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge", "microsoft-edge"):
        if shutil.which(n):
            return shutil.which(n)
    roots = [os.environ.get(k) for k in ("ProgramFiles", "ProgramFiles(x86)", "LocalAppData")]
    at = [Path(r) / p for r in roots if r for p in ("Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe")]
    at += [Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"), Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge")]
    for p in at:
        if p.exists():
            return str(p)
    raise RuntimeError("Needs Chrome, Edge or Chromium for the pictures.")


def shoot(jobs) -> list[Image.Image]:
    """jobs: [(GLB file, clay instead of its materials, yaw in degrees, height of the middle in m, height of the view in m)]"""
    import websockets
    files = {str(Path(j[0]).resolve()) for j in jobs}; names = {f: f"{i}.glb" for i, f in enumerate(sorted(files))}
    tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)

    class Page(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def do_GET(self):
            hit = next((f for f, n in names.items() if self.path == "/" + n), None)
            b = Path(hit).read_bytes() if hit else HTML.encode()
            self.send_response(200); self.send_header("Content-Type", "model/gltf-binary" if hit else "text/html"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Page); threading.Thread(target=srv.serve_forever, daemon=True).start()
    pr = subprocess.Popen([browser(), "--headless=new", "--remote-debugging-port=0", f"--user-data-dir={tmp.name}", "--window-size=800,800", "--no-first-run", "about:blank"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    async def main():
        note = Path(tmp.name) / "DevToolsActivePort"
        for _ in range(60):
            if note.exists() and note.read_text().strip(): break
            await asyncio.sleep(.5)
        port = note.read_text().split()[0]; tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json"))
        ws = await websockets.connect(next(t for t in tabs if t["type"] == "page")["webSocketDebuggerUrl"], max_size=None); n = 0

        async def cmd(m, **p):
            nonlocal n; n += 1; me = n; await ws.send(json.dumps({"id": me, "method": m, "params": p}))
            while True:
                r = json.loads(await ws.recv())
                if r.get("id") == me: return r.get("result", r)

        async def js(e):
            q = await cmd("Runtime.evaluate", expression=e, awaitPromise=True, returnByValue=True)
            if "exceptionDetails" in q: raise RuntimeError(json.dumps(q["exceptionDetails"])[:500])
            return q["result"].get("value")
        await cmd("Page.navigate", url=f"http://127.0.0.1:{srv.server_port}/")
        for _ in range(60):
            await asyncio.sleep(.25)
            if await js("window.ready"): break
        else:
            raise RuntimeError("three.js did not load (it comes from cdn.jsdelivr.net)")
        out = []
        for f, *a in jobs:
            args = [names[str(Path(f).resolve())], *a]
            out.append(Image.open(io.BytesIO(base64.b64decode((await js("go(%s)" % ",".join(json.dumps(x) for x in args))).split(",")[1]))).convert("RGB"))
        await cmd("Browser.close"); return out
    try:
        return asyncio.run(main())
    except BaseException:
        pr.kill(); raise
    finally:
        srv.shutdown(); pr.wait(20); tmp.cleanup()


def sheet(rows, px=520) -> Image.Image:
    return Image.fromarray(np.concatenate([np.concatenate([np.asarray(i.resize((px, px), Image.LANCZOS)) for i in r], 1) for r in rows]))
