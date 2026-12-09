"""Smoke test for lmq serve (needs a running server on port 8089). Multi-turn prefix reuse with a long system prompt."""
import json,urllib.request,time,sys
def call(body):
    r=urllib.request.Request("http://127.0.0.1:8089/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})
    t=time.time(); x=json.load(urllib.request.urlopen(r,timeout=1200)); return x,time.time()-t
para="The build system compiles every module in dependency order and caches objects by content hash so unchanged files are skipped. "
sysmsg="You are a coding agent. Rules:\n"+"".join(f"{i}. {para}\n" for i in range(200))
msgs=[{"role":"system","content":sysmsg},{"role":"user","content":"Name one rule number you saw. Answer in one short sentence."}]
for turn in range(3):
    x,dt=call({"messages":msgs,"max_tokens":300})
    m=x["choices"][0]["message"]; print(turn,round(dt,1),"s",x["usage"],repr(m["content"][:80]))
    msgs.append({"role":"assistant","content":m["content"]}); msgs.append({"role":"user","content":"And another one? One short sentence."})
