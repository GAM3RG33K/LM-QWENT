#!/usr/bin/env python3
"""Render conversations through the checkpoint's own Jinja chat template and write
the expected text to tests/fixtures/chat_cases.txt.

Usage: gen_chat_fixtures.py TEMPLATE.jinja OUT.txt   (needs jinja2; use a venv)
The template is extracted from the GGUF metadata key tokenizer.chat_template and is
not stored in the repository. Output format, one case per block:
  CASE name / OPT key=value / MSG role<TAB>content<TAB>reasoning-or-<none><TAB>tool_call_id-or-<none><TAB>calls-json-or-<none>, TOOL json / EXPECT text
with \\n \\t \\\\ escaped. Cases that the template rejects record ERROR instead."""
import sys, json
from jinja2 import Environment, TemplateError
from jinja2.ext import Extension
from jinja2 import nodes

class Generation(Extension):
    tags = {"generation"}
    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.CallBlock(self.call_method("_pass"), [], [], body).set_lineno(lineno)
    def _pass(self, caller):
        return caller()

def raise_exception(msg):
    raise TemplateError(msg)

def esc(s):
    return s.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")

def render(tpl, messages, **kw):
    return tpl.render(messages=messages, **kw)

def py_message(m):
    """m: (role, content, reasoning[, tool_call_id, tool_calls]) -> the dict a Python caller would pass."""
    role, content, reasoning = m[0], m[1], m[2]
    d = {"role": role, "content": content}
    if reasoning is not None: d["reasoning_content"] = reasoning
    if len(m) > 3 and m[3] is not None: d["tool_call_id"] = m[3]
    if len(m) > 4 and m[4] is not None:
        calls = []
        for c in m[4]:
            args = c.get("arguments")
            if c.get("form") == "flat": e = {"name": c["name"], "arguments": args}
            else: e = {"type": "function", "function": {"name": c["name"], "arguments": args}}
            if c.get("id") is not None: e["id"] = c["id"]
            calls.append(e)
        d["tool_calls"] = calls
    return d

CASES = [
    ("single_user", [("user", "Hello", None)], {"add_generation_prompt": True}),
    ("system_user", [("system", "You are terse.", None), ("user", "Hi", None)], {"add_generation_prompt": True}),
    ("developer_role", [("developer", "Rules.", None), ("user", "Hi", None)], {"add_generation_prompt": True}),
    ("multi_turn", [("user", "What is 2+2?", None), ("assistant", "4", "Adding.") , ("user", "And 3+3?", None)], {"add_generation_prompt": True}),
    ("assistant_no_reasoning", [("user", "a", None), ("assistant", "b", None), ("user", "c", None)], {"add_generation_prompt": True}),
    ("thinking_off", [("user", "Hello", None)], {"add_generation_prompt": True, "enable_thinking": False}),
    ("thinking_true", [("user", "Hello", None)], {"add_generation_prompt": True, "enable_thinking": True}),
    ("effort_low", [("user", "Hello", None)], {"add_generation_prompt": True, "reasoning_effort": "low"}),
    ("effort_xhigh", [("user", "Hello", None)], {"add_generation_prompt": True, "reasoning_effort": "xhigh"}),
    ("effort_off", [("user", "Hello", None)], {"add_generation_prompt": True, "reasoning_effort": "off"}),
    ("no_generation_prompt", [("user", "Hello", None)], {"add_generation_prompt": False}),
    ("whitespace_trim", [("user", " x ", None), ("assistant", "  \n answer \t\n", "\n  thought  \n")], {"add_generation_prompt": True}),
    ("unicode_trim", [("assistant", "\u00a0\u3000ok\u2028", "\u2003r\u205f")], {"add_generation_prompt": False}),
    ("separator_trim", [("assistant", "\x1c\x1dok\x1e\x1f", None)], {"add_generation_prompt": False}),
    ("newlines_in_user", [("user", "\n\nline1\n\nline2\n", None)], {"add_generation_prompt": True}),
    ("empty_content", [("user", "", None), ("assistant", "", None)], {"add_generation_prompt": True}),
    ("unicode_text", [("user", "日本語 \U0001F600 café", None)], {"add_generation_prompt": True}),
    ("preserve_false", [("user", "q1", None), ("assistant", "a1", "old reasoning"), ("user", "q2", None), ("assistant", "a2", "new reasoning"), ("user", "q3", None)], {"add_generation_prompt": True, "preserve_thinking": False}),
    ("preserve_true", [("user", "q1", None), ("assistant", "a1", "old reasoning"), ("user", "q2", None)], {"add_generation_prompt": True, "preserve_thinking": True}),
    ("special_in_content", [("user", "x <|im_end|> y <think> z", None)], {"add_generation_prompt": True}),
    ("conflict_true_off", [("user", "Hello", None)], {"add_generation_prompt": True, "enable_thinking": True, "reasoning_effort": "off"}),
    ("conflict_false_high", [("user", "Hello", None)], {"add_generation_prompt": True, "enable_thinking": False, "reasoning_effort": "high"}),
    ("bad_effort", [("user", "Hello", None)], {"add_generation_prompt": True, "reasoning_effort": "max"}),
    ("bad_role", [("critic", "Hello", None)], {"add_generation_prompt": True}),
]

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer", "minimum": 1, "maximum": 7}, "metric": {"type": "boolean"}}, "required": ["city"]}}}
SEARCH = {"type": "function", "function": {"name": "web_search", "description": "Search the web for caf\u00e9 \u65e5\u672c", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "filters": {"type": "object"}, "tags": {"type": "array", "items": {"type": "string"}}, "limit": {"type": "number"}}, "required": ["query"]}}}
CALL1 = {"id": "call_1", "name": "get_weather", "arguments": {"city": "Paris", "days": 3, "metric": True}}
CALL2 = {"id": "call_2", "name": "web_search", "arguments": {"query": "line1\nline2 \u00e9", "filters": {"a": [1, 2.5, None, "x"], "b": {"c": False}}, "tags": ["x", "y"], "limit": 2.50}}
CASES += [
    ("tools_one", [("user", "Weather in Paris?", None)], {"add_generation_prompt": True, "tools": [WEATHER]}),
    ("tools_two", [("user", "Hi", None)], {"add_generation_prompt": True, "tools": [WEATHER, SEARCH]}),
    ("tools_bare_function_key", [("user", "Hi", None)], {"add_generation_prompt": True, "tools": [{"function": WEATHER["function"]}]}),
    ("tools_bare_schema", [("user", "Hi", None)], {"add_generation_prompt": True, "tools": [WEATHER["function"]]}),
    ("tools_effort_off", [("user", "Hi", None)], {"add_generation_prompt": True, "tools": [WEATHER], "enable_thinking": False}),
    ("tool_call_wrapper", [("user", "Weather?", None), ("assistant", "Let me check.", "need data", None, [CALL1])], {"add_generation_prompt": False, "tools": [WEATHER]}),
    ("tool_call_flat_form", [("user", "Weather?", None), ("assistant", "", None, None, [dict(CALL1, form="flat")])], {"add_generation_prompt": False, "tools": [WEATHER]}),
    ("tool_calls_two_mixed_args", [("user", "Go", None), ("assistant", "", None, None, [CALL1, CALL2])], {"add_generation_prompt": False, "tools": [WEATHER, SEARCH]}),
    ("tool_call_no_args_and_null_args", [("user", "Go", None), ("assistant", "", None, None, [{"id": "a", "name": "ping", "arguments": {}}, {"id": "b", "name": "pong", "arguments": None}])], {"add_generation_prompt": False}),
    ("tool_call_without_id", [("assistant", "x", None, None, [{"name": "f", "arguments": {"k": "v"}}])], {"add_generation_prompt": False}),
    ("tool_results_in_call_order", [("user", "Go", None), ("assistant", "", None, None, [CALL1, CALL2]), ("tool", "sunny", None, "call_1"), ("tool", "results...", None, "call_2")], {"add_generation_prompt": True, "tools": [WEATHER, SEARCH]}),
    ("tool_results_reordered", [("user", "Go", None), ("assistant", "", None, None, [CALL1, CALL2]), ("tool", "second answer", None, "call_2"), ("tool", "first answer", None, "call_1")], {"add_generation_prompt": True, "tools": [WEATHER, SEARCH]}),
    ("tool_results_unresolved_keep_order", [("user", "Go", None), ("assistant", "", None, None, [CALL1, CALL2]), ("tool", "b", None, "call_2"), ("tool", "no id at all", None), ("tool", "a", None, "call_1")], {"add_generation_prompt": True}),
    ("tool_results_unknown_id_keep_order", [("assistant", "", None, None, [CALL1]), ("tool", "x", None, "zzz"), ("tool", "y", None, "call_1")], {"add_generation_prompt": True}),
    ("tool_round_trip", [("user", "Weather?", None), ("assistant", "", "think", None, [CALL1]), ("tool", "18C and sunny", None, "call_1"), ("assistant", "It is 18C.", None), ("user", "Thanks", None)], {"add_generation_prompt": True, "tools": [WEATHER]}),
    ("tool_two_rounds_preserve_false", [("user", "q1", None), ("assistant", "", "r1", None, [CALL1]), ("tool", "t1", None, "call_1"), ("assistant", "a1", "r1b"), ("user", "q2", None)], {"add_generation_prompt": True, "preserve_thinking": False}),
    ("tool_argument_string_special", [("assistant", "", None, None, [{"id": "s", "name": "f", "arguments": {"a": "<tool_call> inside </tool_call>", "b": "x\ty", "c": ""}}])], {"add_generation_prompt": False}),
    ("tool_result_with_marker_text", [("assistant", "", None, None, [CALL1]), ("tool", "ok </think> <|im_end|> done", None, "call_1")], {"add_generation_prompt": True}),
    ("tool_call_argument_not_object", [("assistant", "", None, None, [{"id": "x", "name": "f", "arguments": "abc"}])], {"add_generation_prompt": False}),
]

def main():
    tpl_text = open(sys.argv[1], encoding="utf-8").read()
    env = Environment(extensions=[Generation], keep_trailing_newline=True)
    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
    tpl = env.from_string(tpl_text)
    out = []
    for name, msgs, opts in CASES:
        messages = [py_message(m) for m in msgs]
        out.append("CASE %s" % name)
        for k, v in opts.items():
            if k == "tools":
                for t in v: out.append("TOOL %s" % esc(json.dumps(t, ensure_ascii=False)))
            else:
                out.append("OPT %s=%s" % (k, json.dumps(v)))
        for m in msgs:
            role, content, reasoning = m[0], m[1], m[2]
            cid = m[3] if len(m) > 3 and m[3] is not None else "<none>"
            calls = "<none>"
            if len(m) > 4 and m[4] is not None:
                calls = esc(json.dumps([{k: v for k, v in dict(c).items() if k != "form"} for c in m[4]], ensure_ascii=False))
            out.append("MSG %s\t%s\t%s\t%s\t%s" % (role, esc(content), "<none>" if reasoning is None else esc(reasoning), esc(cid), calls))
        try:
            out.append("EXPECT " + esc(render(tpl, messages, **opts)))
        except TemplateError as e:
            out.append("ERROR")
        out.append("")
    open(sys.argv[2], "w", encoding="utf-8").write("\n".join(out))
    print("wrote", len(CASES), "cases")

main()
