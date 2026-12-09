"""Smoke test for lmq serve (needs a running server on port 8089). Tool-call round trip."""
import json,urllib.request,sys
def call(body):
    r=urllib.request.Request("http://127.0.0.1:8089/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})
    return json.load(urllib.request.urlopen(r,timeout=600))
tools=[{"type":"function","function":{"name":"get_weather","description":"Get weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}]
msgs=[{"role":"system","content":"You are a helpful assistant."},{"role":"user","content":"What's the weather in Paris for 3 days? Use the tool."}]
r=call({"messages":msgs,"tools":tools,"max_tokens":800,"reasoning_effort":"none"})
m=r["choices"][0]["message"]; print(json.dumps(r["choices"][0],indent=1)[:900]); print(r["usage"])
msgs.append(m)
for tc in m.get("tool_calls",[]):
    msgs.append({"role":"tool","tool_call_id":tc["id"],"content":"Sunny, 21C, light wind"})
r=call({"messages":msgs,"tools":tools,"max_tokens":400,"reasoning_effort":"none"})
print(r["choices"][0]["message"], r["choices"][0]["finish_reason"], r["usage"])
