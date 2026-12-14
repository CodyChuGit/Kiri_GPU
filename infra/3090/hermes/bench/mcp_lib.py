import json, urllib.request, time
class Client:
    def __init__(self, url="http://127.0.0.1:8410/mcp"):
        self.url, self.sid = url, None
        self.rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "b", "version": "1"}})
        self.rpc("notifications/initialized", id=None)
    def rpc(self, method, params=None, id=1, timeout=900):
        h = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if self.sid: h["mcp-session-id"] = self.sid
        b = {"jsonrpc": "2.0", "method": method}
        if id is not None: b["id"] = id
        if params is not None: b["params"] = params
        r = urllib.request.urlopen(urllib.request.Request(self.url, json.dumps(b).encode(), h), timeout=timeout)
        self.sid = r.headers.get("mcp-session-id") or self.sid
        for line in r.read().decode().splitlines():
            if line.startswith("data: {"): return json.loads(line[6:])
    def call(self, name, args):
        t = time.time(); r = self.rpc("tools/call", {"name": name, "arguments": args}, id=int(t * 1000) % 10**9)
        dt = time.time() - t
        if "error" in r: return dt, {"rpc_error": r["error"]}
        res = r["result"]; txt = res["content"][0]["text"]
        try: v = json.loads(txt)
        except Exception: v = {"text": txt}
        if res.get("isError") and isinstance(v, dict): v["isError"] = True
        return dt, v
def save_last(jid): open("/tmp/claude-1000/hb/lastjob", "w").write(jid)
