#!/usr/bin/env python3
"""MCP server over stdio for the tests: newline-delimited JSON-RPC, tools echo, add and slow."""
import json, sys, time
TOOLS = [{"name": "echo", "description": "Echo text back", "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
         {"name": "slow", "description": "Sleeps", "inputSchema": {"type": "object", "properties": {"seconds": {"type": "number"}}, "required": ["seconds"]}},
         {"name": "fail", "description": "Always an error result", "inputSchema": {"type": "object", "properties": {}}}]
sys.stderr.write("mock mcp starting\n")
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    msg = json.loads(line)
    if "id" not in msg: continue
    m = msg["method"]
    def send(o): sys.stdout.write(json.dumps(o) + "\n"); sys.stdout.flush()
    if m == "initialize":
        send({"jsonrpc": "2.0", "method": "notifications/message", "params": {"level": "info", "data": "hi"}})
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}, "serverInfo": {"name": "mock-stdio", "version": "1"}}})
    elif m == "tools/list": send({"jsonrpc": "2.0", "id": msg["id"], "result": {"tools": TOOLS}})
    elif m == "tools/call":
        p = msg["params"]
        if p["name"] == "echo": send({"jsonrpc": "2.0", "id": msg["id"], "result": {"content": [{"type": "text", "text": p["arguments"]["text"]}]}})
        elif p["name"] == "slow": time.sleep(float(p["arguments"]["seconds"])); send({"jsonrpc": "2.0", "id": msg["id"], "result": {"content": [{"type": "text", "text": "done"}]}})
        else: send({"jsonrpc": "2.0", "id": msg["id"], "result": {"isError": True, "content": [{"type": "text", "text": "it failed"}]}})
    else: send({"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": "method not found"}})
