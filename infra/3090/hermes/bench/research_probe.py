"""Run inside rt-hermes with its venv: 5 web_search + fetch + crawl through the research MCP (same mcp SDK Hermes uses)."""
import asyncio, json, time
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
QUERIES = ["RTX 3090 24GB VRAM llama.cpp benchmark", "Nous Research Hermes Agent", "SearXNG JSON API", "kiri container runtime", "Qwen3 ASR 1.7B"]
async def main():
    async with streamable_http_client("http://127.0.0.1:8790/mcp") as streams:
      r, w = streams[0], streams[1]
      if True:
        async with ClientSession(r, w) as s:
            await s.initialize()
            await s.call_tool("project_new", {"name": "hermes-probe"})
            rows = []; urls = []
            for q in QUERIES:
                t = time.time(); res = await s.call_tool("web_search", {"query": q, "n": 5}); dt = time.time() - t
                txt = res.content[0].text
                try: v = json.loads(txt); hits = v.get("results", v) if isinstance(v, dict) else v; n = len(hits)
                except Exception: n, hits = 0, []
                if n and isinstance(hits, list) and isinstance(hits[0], dict): urls.append(hits[0].get("url"))
                rows.append(("web_search", q, round(dt, 2), n, res.isError))
            for u in urls[:3]:
                t = time.time(); res = await s.call_tool("fetch", {"url": u, "max_chars": 2000}); dt = time.time() - t
                rows.append(("fetch", u[:60], round(dt, 2), len(res.content[0].text), res.isError or '"error"' in res.content[0].text[:200]))
            t = time.time(); res = await s.call_tool("crawl", {"start_url": "https://docs.searxng.org/dev/search_api.html", "max_pages": 3}); dt = time.time() - t
            rows.append(("crawl", "docs.searxng.org x3", round(dt, 2), len(res.content[0].text), res.isError or '"error"' in res.content[0].text[:200]))
            for r_ in rows: print("%-10s %-62s %6.2fs size=%-6s error=%s" % r_)
asyncio.run(main())
