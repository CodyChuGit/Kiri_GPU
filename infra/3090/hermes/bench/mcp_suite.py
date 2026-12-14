#!/usr/bin/env python3
"""Calls every box-mcp tool (and edge cases) over MCP streamable HTTP; prints pass/fail + timings."""
import json, sys, time, urllib.request
URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8410/mcp"
H = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
sid = None
def rpc(method, params=None, id=1, timeout=600):
    global sid
    h = dict(H)
    if sid: h["mcp-session-id"] = sid
    body = {"jsonrpc": "2.0", "method": method}
    if id is not None: body["id"] = id
    if params is not None: body["params"] = params
    r = urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), h), timeout=timeout)
    sid = r.headers.get("mcp-session-id") or sid
    txt = r.read().decode()
    for line in txt.splitlines():
        if line.startswith("data: {"):
            return json.loads(line[6:])
    return None
def call(name, args, timeout=600):
    t = time.time()
    r = rpc("tools/call", {"name": name, "arguments": args}, id=int(t), timeout=timeout)
    dt = time.time() - t
    if "error" in r: return dt, {"rpc_error": r["error"]}, True
    res = r["result"]; text = res["content"][0]["text"]
    try: v = json.loads(text)
    except Exception: v = text
    return dt, v, res.get("isError", False)
rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "suite", "version": "1"}})
rpc("notifications/initialized", id=None)
tools = [t["name"] for t in rpc("tools/list", id=2)["result"]["tools"]]
print(f"{len(tools)} tools: {' '.join(tools)}")
cases = [
  # (name, args, expectation fn, label)
  ("box_status", {}, lambda v: "gpus" in v, "status shows gpus"),
  ("runtime_health", {}, lambda v: v["endpoints"]["research-mcp"] and v["endpoints"]["hermes-gate"], "health sees research+gate"),
  ("disk", {}, lambda v: "/box" in v["df"] or "/" in v["df"], "df output"),
  ("temps", {}, lambda v: len(v["sensors"]) > 0, "cpu sensors"),
  ("logs", {"target": "kiri-sched", "lines": 5}, lambda v: len(v["log"]) > 20 and "No journal" not in v["log"], "journal kiri-sched"),
  ("logs", {"target": "rt-research", "lines": 5}, lambda v: len(v["log"]) > 5, "docker logs rt-research"),
  ("logs", {"target": "kiri-sched; rm -rf /"}, lambda v: "error" in v, "logs rejects shell chars"),
  ("exchange_write", {"path": "hermes/test/a.txt", "content": "hello\n"}, lambda v: v.get("bytes") == 6, "write"),
  ("exchange_write", {"path": "hermes/test/a.txt", "content": "more\n", "append": True}, lambda v: v.get("bytes") == 5, "append"),
  ("exchange_read", {"path": "/box/exchange/hermes/test/a.txt"}, lambda v: v["text"] == "hello\nmore\n", "read back"),
  ("exchange_read", {"path": "hermes/test/a.txt", "offset": 6, "max_bytes": 2}, lambda v: v["text"] == "mo" and v["more"], "paged read"),
  ("exchange_ls", {"path": "hermes/test"}, lambda v: v["entries"][0]["name"] == "a.txt", "ls"),
  ("exchange_read", {"path": "../../etc/passwd"}, lambda v: "error" in v, "blocks ../ escape"),
  ("exchange_read", {"path": "/etc/passwd"}, lambda v: "error" in v, "blocks absolute escape"),
  ("exchange_write", {"path": "/box/exchange/../runtimes/x", "content": "x"}, lambda v: "error" in v, "blocks write escape"),
  ("exchange_read", {"path": "hermes/nope.txt"}, lambda v: "error" in v, "missing file -> error"),
  ("job_status", {"id": "nope"}, lambda v: "error" in v, "unknown job"),
  ("job_list", {}, lambda v: isinstance(v, list), "job list"),
  ("gpu_release", {}, lambda v: "released" in v, "release own holds (none)"),
  ("runtime_stop", {}, lambda v: "error" in v, "runtime_stop needs runtime"),
  ("gpu_lease", {"runtime": "no-such-runtime", "minutes": 1}, lambda v: "error" in v, "lease unknown runtime refused"),
  ("image_generate", {"prompt": "test", "wait_secs": 30}, lambda v: v["state"] in ("failed", "done"), "image (busy or done)"),
  ("speak", {"text": "Testing one two three."}, lambda v: v["state"] == "done" and v["outputs"], "speak"),
  ("speak", {"text": ""}, lambda v: v["state"] == "failed", "speak empty text fails cleanly"),
  ("transcribe", {"path": "hermes/test/a.txt"}, lambda v: v["state"] == "failed", "transcribe non-audio fails cleanly"),
]
fails = 0; last_speech = None
for name, args, ok, label in cases:
    try:
        dt, v, iserr = call(name, args)
        good = bool(ok(v))
    except Exception as e:
        dt, v, good = 0, repr(e), False
    if name == "speak" and isinstance(v, dict) and v.get("outputs"): last_speech = v["outputs"][0]
    fails += not good
    print(f"{'PASS' if good else 'FAIL'} {dt:6.1f}s {name:15} {label}" + ("" if good else f"\n      -> {json.dumps(v)[:400]}"))
if last_speech:
    dt, v, _ = call("transcribe", {"path": last_speech, "language": "en"})
    good = isinstance(v, dict) and "testing one two three" in v.get("result", {}).get("text", "").lower().replace(",", "")
    fails += not good
    print(f"{'PASS' if good else 'FAIL'} {dt:6.1f}s transcribe      round trip -> {v.get('result',{}).get('text') if isinstance(v,dict) else v}")
print(f"\n{fails} failure(s)")
