/* Conversation and reply handling with canned model replies and the real tool registry. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "agent.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static int approvals, events, refuse_all;
static bool approve(void *ctx, const char *tool, const char *args) { (void)ctx; (void)tool; (void)args; approvals++; return !refuse_all; }
static void on_tool(void *ctx, const char *tool, const char *args, const char *result, bool bad) { (void)ctx; (void)tool; (void)args; (void)result; (void)bad; events++; }

int main(void) {
    lmq_tools_config cfg; memset(&cfg, 0, sizeof cfg); lmq_toolset *ts = lmq_toolset_new(&cfg); lmq_toolset_add_builtins(ts);
    size_t ns; char **schemas = lmq_toolset_schemas(ts, &ns);
    lmq_agent ag = { ts, approve, NULL, on_tool, NULL, schemas, ns, 0 };
    lmq_conv *c = lmq_conv_new(); lmq_conv_add(c, "user", "What is 6 times 7, and what time is it?");
    char err[200]; size_t n; const lmq_chat_msg *m;

    /* a reply with reasoning and two calls */
    const char *r1 = "I should compute and check the time.</think>\nLet me do both.\n<tool_call>\n<function=calculator>\n<parameter=expression>\n6*7\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=current_time>\n</function>\n</tool_call>";
    int k = lmq_agent_add_reply(c, &ag, r1, err, sizeof err);
    m = lmq_conv_messages(c, &n);
    CHECK(k == 2 && n == 4 && approvals == 2 && events == 2, "two calls run: k=%d n=%zu approvals=%d events=%d", k, n, approvals, events);
    CHECK(!strcmp(m[1].role, "assistant") && !strcmp(m[1].content, "Let me do both.") && m[1].reasoning && !strcmp(m[1].reasoning, "I should compute and check the time."), "assistant message split into reasoning and content");
    CHECK(m[1].n_tool_calls == 2 && !strcmp(m[1].tool_calls[0].name, "calculator") && !strcmp(m[1].tool_calls[0].arguments, "{\"expression\": \"6*7\"}") && !strcmp(m[1].tool_calls[1].arguments, "{}"), "calls recorded with arguments");
    CHECK(!strcmp(m[2].role, "tool") && !strcmp(m[2].content, "42") && !strcmp(m[2].tool_call_id, m[1].tool_calls[0].id), "first result linked to its call: %s", m[2].content);
    CHECK(!strcmp(m[3].role, "tool") && strlen(m[3].content) == 20 && !strcmp(m[3].tool_call_id, m[1].tool_calls[1].id), "second result: %s", m[3].content);
    /* the whole conversation renders through the template code */
    { char text[8192]; lmq_chat_opts o = lmq_chat_default_opts(); o.tools = (const char *const *)schemas; o.n_tools = ns;
      int64_t len = lmq_chat_render_text(m, n, &o, text, sizeof text); CHECK(len > 0 && strstr(text, "<tool_call>\n<function=calculator>") && strstr(text, "<|im_start|>tool\n42\n<|im_end|>"), "conversation with tools renders"); }

    /* final answer */
    k = lmq_agent_add_reply(c, &ag, "The result is 42.", err, sizeof err);
    m = lmq_conv_messages(c, &n);
    CHECK(k == 0 && n == 5 && !strcmp(lmq_conv_last_answer(c), "The result is 42.") && !m[4].reasoning, "plain answer: k=%d", k);

    /* a tool error is passed back, not fatal */
    k = lmq_agent_add_reply(c, &ag, "<tool_call>\n<function=calculator>\n<parameter=expression>\n1/0\n</parameter>\n</function>\n</tool_call>", err, sizeof err);
    m = lmq_conv_messages(c, &n);
    CHECK(k == 1 && !strncmp(m[n - 1].content, "Error: division by zero", 23), "tool error returned to the model: %s", m[n - 1].content);
    k = lmq_agent_add_reply(c, &ag, "<tool_call>\n<function=no_such_tool>\n</function>\n</tool_call>", err, sizeof err);
    m = lmq_conv_messages(c, &n); CHECK(k == 1 && strstr(m[n - 1].content, "unknown tool"), "unknown tool: %s", m[n - 1].content);

    /* refusal */
    refuse_all = 1; int before = events;
    k = lmq_agent_add_reply(c, &ag, "<tool_call>\n<function=calculator>\n<parameter=expression>\n2+2\n</parameter>\n</function>\n</tool_call>", err, sizeof err);
    m = lmq_conv_messages(c, &n); CHECK(k == 1 && !strcmp(m[n - 1].content, "The user declined to run this tool.") && events == before + 1, "declined call: %s", m[n - 1].content);
    refuse_all = 0;

    /* too many calls in one reply */
    { char many[4000] = ""; for (int i = 0; i < 10; i++) strcat(many, "<tool_call>\n<function=current_time>\n</function>\n</tool_call>");
      lmq_agent small = ag; small.max_calls_per_reply = 3; size_t n0; lmq_conv_messages(c, &n0);
      k = lmq_agent_add_reply(c, &small, many, err, sizeof err); m = lmq_conv_messages(c, &n);
      CHECK(k == 10 && n == n0 + 1 + 10 && strstr(m[n - 1].content, "too many tool calls") && strlen(m[n - 8].content) == 20, "call limit: k=%d", k); }

    /* malformed call: kept as the answer, reported */
    k = lmq_agent_add_reply(c, &ag, "<tool_call>\n<function=calculator>\n<parameter=expression>\n1+1\n", err, sizeof err);
    m = lmq_conv_messages(c, &n); CHECK(k < 0 && err[0] && !strcmp(m[n - 1].role, "assistant") && strstr(m[n - 1].content, "<tool_call>"), "malformed call: %s", err);

    /* thinking off: the whole reply is the answer */
    k = lmq_agent_add_reply(c, &ag, "  Just text.  ", err, sizeof err); m = lmq_conv_messages(c, &n);
    CHECK(k == 0 && !strcmp(m[n - 1].content, "Just text.") && !m[n - 1].reasoning, "trimmed plain reply");
    /* tool ids are unique across the whole conversation */
    { int seen = 0; for (size_t i = 0; i < n; i++) for (size_t j = 0; j < m[i].n_tool_calls; j++) for (size_t x = 0; x < n; x++) for (size_t y = 0; y < m[x].n_tool_calls; y++) if (!strcmp(m[i].tool_calls[j].id, m[x].tool_calls[y].id) && (i != x || j != y)) seen++; CHECK(seen == 0, "duplicate call ids"); }
    /* the grown conversation still renders and every tool message has its call */
    { char *text = malloc(65536); lmq_chat_opts o = lmq_chat_default_opts(); o.tools = (const char *const *)schemas; o.n_tools = ns; int64_t len = lmq_chat_render_text(m, n, &o, text, 65536); CHECK(len > 0, "full conversation renders (%lld)", (long long)len); free(text); }

    lmq_toolset_free_schemas(schemas, ns); lmq_conv_free(c); lmq_toolset_free(ts);
    printf("agent: reply splitting, call execution, approval, errors, limits and rendering of the grown conversation checked\n%s\n", fails ? "FAILED" : "passed");
    return fails != 0;
}
