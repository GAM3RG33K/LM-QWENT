#!/usr/bin/env python3
"""Render conversations through the checkpoint's own Jinja chat template and write
the expected text to tests/fixtures/chat_cases.txt.

Usage: gen_chat_fixtures.py TEMPLATE.jinja OUT.txt   (needs jinja2; use a venv)
The template is extracted from the GGUF metadata key tokenizer.chat_template and is
not stored in the repository. Output format, one case per block:
  CASE name / OPT key=value / MSG role<TAB>content<TAB>reasoning-or-<none> / EXPECT text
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

def main():
    tpl_text = open(sys.argv[1], encoding="utf-8").read()
    env = Environment(extensions=[Generation], keep_trailing_newline=True)
    env.globals["raise_exception"] = raise_exception
    tpl = env.from_string(tpl_text)
    out = []
    for name, msgs, opts in CASES:
        messages = []
        for role, content, reasoning in msgs:
            m = {"role": role, "content": content}
            if reasoning is not None:
                m["reasoning_content"] = reasoning
            messages.append(m)
        out.append("CASE %s" % name)
        for k, v in opts.items():
            out.append("OPT %s=%s" % (k, json.dumps(v)))
        for role, content, reasoning in msgs:
            out.append("MSG %s\t%s\t%s" % (role, esc(content), "<none>" if reasoning is None else esc(reasoning)))
        try:
            out.append("EXPECT " + esc(render(tpl, messages, **opts)))
        except TemplateError as e:
            out.append("ERROR")
        out.append("")
    open(sys.argv[2], "w", encoding="utf-8").write("\n".join(out))
    print("wrote", len(CASES), "cases")

main()
