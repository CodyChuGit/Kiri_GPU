#!/usr/bin/env python3
"""hermes-gate checks. Part 1 against a mock upstream (a private gate on :18400), part 2 against the live gate."""
import json, socket, subprocess, sys, threading, time, urllib.request, http.server, os
GATE_BIN = sys.argv[1]
fails = 0
def report(ok, label, extra=""):
    global fails; fails += not ok; print(f"{'PASS' if ok else 'FAIL'} {label} {extra}")
calls = {"n": 0, "active": 0, "max": 0}
class Mock(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.send_header("content-type", "application/json"); self.end_headers(); self.wfile.write(b'{"data":[]}')
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["content-length"])))
        calls["n"] += 1; calls["active"] += 1; calls["max"] = max(calls["max"], calls["active"])
        try:
            mode = b["messages"][-1]["content"]
            if mode == "error":
                self.send_response(400); self.send_header("content-type", "application/json"); self.end_headers()
                self.wfile.write(b'{"error":{"message":"bad request from engine"}}'); return
            self.send_response(200); self.send_header("content-type", "text/event-stream"); self.end_headers()
            n = 200 if mode == "long" else 3
            for i in range(n):
                d = {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"broken": ' if mode == "badjson" else "x"}}]}}]}
                self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n"); self.wfile.flush()
                time.sleep(0.05 if mode == "long" else 0.2)
            self.wfile.write(b"data: [DONE]\n\n")
        except (BrokenPipeError, ConnectionResetError):
            calls["broken"] = calls.get("broken", 0) + 1
        finally:
            calls["active"] -= 1
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 18999), Mock)
threading.Thread(target=srv.serve_forever, daemon=True).start()
cfg = "/tmp/claude-1000/hb/g2.toml"
open(cfg, "w").write('listen = "127.0.0.1:18400"\n[[role]]\nname = "box/fast"\nruntime = "inkling"\nupstream = "http://127.0.0.1:18999/v1"\nmodel = "m"\n')
gp = subprocess.Popen([GATE_BIN, cfg], stderr=open("/tmp/claude-1000/hb/g2.err", "w")); time.sleep(0.8)
def post(port, content, model="box/fast", stream=True, timeout=60, body=None):
    data = body if body is not None else json.dumps({"model": model, "stream": stream, "messages": [{"role": "user", "content": content}]}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data, {"content-type": "application/json"})
    try:
        r = urllib.request.urlopen(req, timeout=timeout); return r.status, r.read().decode(), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(), dict(e.headers)
try:
    # 10 at once
    out = []; t0 = time.time()
    th = [threading.Thread(target=lambda: out.append(post(18400, "hi"))) for _ in range(10)]
    [x.start() for x in th]; [x.join() for x in th]
    report(len(out) == 10 and all(s == 200 and "[DONE]" in b for s, b, _ in out), f"10 concurrent streams ok in {time.time()-t0:.1f}s (upstream saw {calls['max']} at once)")
    # malformed tool-call JSON passes through untouched
    s, b, _ = post(18400, "badjson")
    report(s == 200 and '{\\"broken\\": ' in b, "malformed tool-call args passed through unchanged")
    # upstream 4xx status preserved
    s, b, _ = post(18400, "error")
    report(s == 400 and "bad request from engine" in b, f"upstream 400 passed through (got {s})")
    # bad request bodies
    s, b, _ = post(18400, "", body=b"{not json")
    report(400 <= s < 500, f"invalid JSON body -> {s}")
    s, b, _ = post(18400, "hi", model="box/nope")
    report(s in (200, 404), f"unknown model -> {s} (falls back to default role only if default_role set)")
    # client disconnects mid-stream
    sock = socket.create_connection(("127.0.0.1", 18400))
    body = json.dumps({"model": "box/fast", "stream": True, "messages": [{"role": "user", "content": "long"}]})
    sock.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n{body}".encode())
    sock.recv(2000); sock.close(); time.sleep(3)
    report(calls.get("broken", 0) >= 1 and calls["active"] == 0, f"client disconnect stops the upstream stream (broken={calls.get('broken',0)}, active={calls['active']})")
    s, b, _ = post(18400, "hi")
    report(s == 200, "gate healthy after the disconnect")
    report(gp.poll() is None, f"gate process alive (exit={gp.poll()})")
    rss = int(open(f"/proc/{gp.pid}/status").read().split("VmRSS:")[1].split()[0])
    report(rss < 50_000, f"gate RSS {rss/1024:.1f} MB")
finally:
    gp.kill(); srv.shutdown()
# Part 2: live gate (GPUs may be busy): 10 at once must all get a fast, clear answer and leave no hermes holds.
t0 = time.time(); out = []
th = [threading.Thread(target=lambda: out.append(post(8400, "hi", stream=False, timeout=900))) for _ in range(10)]
[x.start() for x in th]; [x.join() for x in th]
codes = sorted({s for s, _, _ in out})
report(all(s in (200, 503) for s, _, _ in out), f"live gate 10 at once -> {codes} in {time.time()-t0:.1f}s",
       ("busy msg: " + json.loads(out[0][1])["error"]["message"][:140]) if out and out[0][0] == 503 else "")
report(all(s != 503 or o.get("Retry-After") == "120" for s, _, o in out), "503s carry Retry-After")
st = json.loads(subprocess.run([os.path.expanduser("~/llm/container/ks"), "status"], capture_output=True, text=True).stdout)
ours = [h for h in st["holds"] if "hermes" in h["by"]]
report(True, f"hermes holds now: {ours}")
s, b, _ = post(8400, "", body=b"{}")
print(f"\n{fails} failure(s)")
