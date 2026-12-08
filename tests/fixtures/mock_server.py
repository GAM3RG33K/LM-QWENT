#!/usr/bin/env python3
"""Local HTTP server for the tool tests: a SearXNG-like search endpoint, pages, a redirect and
a Streamable-HTTP MCP endpoint (JSON and SSE replies). Prints 'PORT <n>' then serves until killed."""
import json, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

MCP_TOOLS = [{"name": "echo", "description": "Echo text back", "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
             {"name": "add", "description": "Add two numbers", "inputSchema": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]}}]
SESSION = "sess-123"

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def _send(self, code, body, ctype="text/plain; charset=utf-8", extra=None):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(data)))
        for k, v in (extra or {}).items(): self.send_header(k, v)
        self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        if u.path == "/search":
            if q.get("format") != ["json"]: return self._send(403, "json disabled")
            qs = q.get("q", [""])[0]
            results = [{"title": "Result %d for %s" % (i, qs), "url": "http://example.test/%d" % i, "content": "Snippet %d " % i + "x" * 400} for i in range(1, 8)]
            if qs == "nothing": results = []
            return self._send(200, json.dumps({"query": qs, "results": results}), "application/json")
        if u.path == "/page": return self._send(200, "<html><head><title>T</title><style>p{}</style></head><body><h1>Heading</h1><p>Hello &amp; welcome<script>var x=1;</script></p><ul><li>one</li><li>two</li></ul></body></html>", "text/html")
        if u.path == "/text": return self._send(200, "plain text body")
        if u.path == "/big": return self._send(200, "A" * 700000)
        if u.path == "/binary": return self._send(200, b"\x00\x01\x02", "application/octet-stream")
        if u.path == "/missing": return self._send(404, "nope")
        if u.path == "/redirect-private": return self._send(302, "", extra={"Location": "http://10.0.0.1/secret"})
        if u.path == "/redirect-ok": return self._send(302, "", extra={"Location": "/text"})
        if u.path == "/slow":
            import time; time.sleep(8); return self._send(200, "late")
        self._send(404, "unknown")
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0)); raw = self.rfile.read(n)
        if self.path.startswith("/mcp"):
            try: msg = json.loads(raw)
            except Exception: return self._send(400, "bad json")
            if "id" not in msg: return self._send(202, "")        # notification
            m = msg["method"]; sid = self.headers.get("Mcp-Session-Id")
            def ok(result): return {"jsonrpc": "2.0", "id": msg["id"], "result": result}
            if m == "initialize": resp = ok({"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}, "serverInfo": {"name": "mock", "version": "1"}}); extra = {"Mcp-Session-Id": SESSION}
            elif sid != SESSION: return self._send(400, "no session")
            elif m == "tools/list": resp = ok({"tools": MCP_TOOLS}); extra = {}
            elif m == "tools/call":
                p = msg["params"]; a = p["arguments"]
                if p["name"] == "echo": resp = ok({"content": [{"type": "text", "text": a["text"]}], "isError": False})
                elif p["name"] == "add": resp = ok({"content": [{"type": "text", "text": str(a["a"] + a["b"])}, {"type": "image", "data": "xx", "mimeType": "image/png"}]})
                else: resp = {"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32602, "message": "unknown tool"}}
                extra = {}
            else: resp = {"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": "method not found"}}; extra = {}
            if self.path == "/mcp-sse":
                body = "event: message\ndata: " + json.dumps({"jsonrpc": "2.0", "method": "notifications/message", "params": {"data": "log"}}) + "\n\nevent: message\ndata: " + json.dumps(resp) + "\n\n"
                return self._send(200, body, "text/event-stream", extra)
            return self._send(200, json.dumps(resp), "application/json", extra)
        self._send(404, "unknown")

srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
print("PORT %d" % srv.server_address[1], flush=True)
srv.serve_forever()
