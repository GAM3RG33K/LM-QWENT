#!/usr/bin/env python3
"""Write tests/fixtures/json_cases.txt: JSON inputs with the text Python's json.dumps
(ensure_ascii=False) produces for them, plus inputs Python rejects.
Format: 'OK<TAB>input<TAB>expected' or 'ERR<TAB>input', with \\n, \\t, \\r and \\\\ escaped.
Usage: gen_json_fixtures.py OUT.txt"""
import json, random, sys, struct

def esc(s): return s.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")

ok = [
 '{}', '[]', 'null', 'true', 'false', '0', '-0', '1', '-1', '123456789012345678901234567890', '1.5', '-2.25', '1e5', '1E5', '1e-5', '1.0e+16', '1e22', '0.0001', '0.00001', '123456789.123456789',
 '"hello"', '"a\\"b"', '"tab\\there"', '"nl\\nx"', '"\\u00e9"', '"\\u4e2d\\u6587"', '"\\ud83d\\ude00"', '"\\u0001\\u001f"', '"\\u007f"', '"\\/"', '"caf\u00e9 \u65e5\u672c \U0001F600"', '""',
 '[1, 2, 3]', '[1,2,3]', ' [ 1 , 2 ] ', '{"a":1,"b":[true,false,null],"c":{"d":"e"}}', '{"b":1,"a":2}', '{"a":1,"a":2}', '{"a":1,"b":2,"a":3}',
 '{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer","minimum":1,"maximum":7.5}},"required":["city"]}}}',
 '[[],[[]],{}]', '{"":1}', '{"k\\u00e9y":"v"}', '[0.1,0.2,0.30000000000000004,1e100,1e-100,5e-324,1.7976931348623157e308]', '[100.0, 10.0, 1.0, 0.5, 2.5e-5]',
]
errs = ['', ' ', '{', '[', '{"a":}', '[1,]', '{"a":1,}', '01', '+1', '1.', '.5', '1e', '"abc', '"\\x"', '"\\u12"', 'tru', 'nul', '[1 2]', '{"a" 1}', '{a:1}', "{'a':1}", '1 2', '[1]]', '"\x01"']
rnd = random.Random(7)
floats = []
for _ in range(500):
    e = rnd.choice([-300, -100, -20, -7, -5, -4, -3, -1, 0, 1, 5, 10, 15, 16, 17, 20, 100, 300])
    floats.append(repr(rnd.uniform(-1, 1) * 10.0 ** e))
for _ in range(100):
    floats.append(repr(struct.unpack('<d', struct.pack('<Q', rnd.getrandbits(64) & 0x7fefffffffffffff))[0]))
lines = []
for t in ok + ['[' + ','.join(floats[i:i + 10]) + ']' for i in range(0, len(floats), 10)]:
    try:
        v = json.loads(t)
    except Exception:
        continue
    lines.append("OK\t%s\t%s" % (esc(t), esc(json.dumps(v, ensure_ascii=False))))
for t in errs:
    try:
        json.loads(t); print("python accepted", repr(t[:20]))
    except Exception:
        lines.append("ERR\t%s" % esc(t))
open(sys.argv[1], "w", encoding="utf-8").write("\n".join(lines) + "\n")
print(len(lines), "cases")
