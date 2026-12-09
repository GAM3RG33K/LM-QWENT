#include "agent.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { lmq_chat_tool_call *calls; size_t n; } callset;

struct lmq_conv {
    lmq_chat_msg *msgs; callset *calls; size_t n, cap, next_call_id;
    char **owned; size_t n_owned, cap_owned;
};

static char *own(lmq_conv *c, char *s) {
    if (c->n_owned == c->cap_owned) { c->cap_owned = c->cap_owned ? c->cap_owned * 2 : 32; c->owned = realloc(c->owned, c->cap_owned * sizeof *c->owned); }
    c->owned[c->n_owned++] = s; return s;
}

lmq_conv *lmq_conv_new(void) { return calloc(1, sizeof(lmq_conv)); }

void lmq_conv_free(lmq_conv *c) {
    if (!c) return;
    for (size_t i = 0; i < c->n_owned; i++) free(c->owned[i]);
    for (size_t i = 0; i < c->n; i++) free(c->calls[i].calls);
    free(c->owned); free(c->msgs); free(c->calls); free(c);
}

static lmq_chat_msg *push(lmq_conv *c) {
    if (c->n == c->cap) { c->cap = c->cap ? c->cap * 2 : 16; c->msgs = realloc(c->msgs, c->cap * sizeof *c->msgs); c->calls = realloc(c->calls, c->cap * sizeof *c->calls); }
    memset(&c->msgs[c->n], 0, sizeof c->msgs[0]); memset(&c->calls[c->n], 0, sizeof c->calls[0]);
    return &c->msgs[c->n++];
}

bool lmq_conv_add(lmq_conv *c, const char *role, const char *content) {
    lmq_chat_msg *m = push(c); m->role = own(c, strdup(role)); m->content = own(c, strdup(content ? content : "")); return true;
}

bool lmq_conv_add_images(lmq_conv *c, const char *role, const char *content, size_t n_images, const char *const *labels) {
    if (!lmq_conv_add(c, role, content)) return false;
    c->msgs[c->n - 1].n_images = n_images;
    if (labels && n_images) {
        const char **copy = calloc(n_images, sizeof *copy); if (!copy) return false;
        own(c, (char *)copy);
        for (size_t i = 0; i < n_images; i++) copy[i] = labels[i] ? own(c, strdup(labels[i])) : NULL;
        c->msgs[c->n - 1].image_labels = copy;
    }
    return true;
}

bool lmq_conv_add_msg(lmq_conv *c, const lmq_chat_msg *src) {
    lmq_chat_msg *m = push(c);
    m->role = own(c, strdup(src->role ? src->role : "user"));
    m->content = own(c, strdup(src->content ? src->content : ""));
    if (src->reasoning) m->reasoning = own(c, strdup(src->reasoning));
    if (src->tool_call_id) m->tool_call_id = own(c, strdup(src->tool_call_id));
    if (src->n_tool_calls) {
        const size_t ai = c->n - 1;
        c->calls[ai].calls = calloc(src->n_tool_calls, sizeof *c->calls[ai].calls); if (!c->calls[ai].calls) return false;
        for (size_t i = 0; i < src->n_tool_calls; i++) {
            lmq_chat_tool_call *tc = &c->calls[ai].calls[i];
            tc->id = own(c, strdup(src->tool_calls[i].id ? src->tool_calls[i].id : "call"));
            tc->name = own(c, strdup(src->tool_calls[i].name ? src->tool_calls[i].name : ""));
            tc->arguments = own(c, strdup(src->tool_calls[i].arguments ? src->tool_calls[i].arguments : "{}"));
            c->calls[ai].n++;
        }
        c->next_call_id += src->n_tool_calls;
    }
    return true;
}

const lmq_chat_msg *lmq_conv_messages(const lmq_conv *c, size_t *n) {
    /* tool_calls pointers live in c->calls; refresh them (the array may have moved) */
    lmq_conv *w = (lmq_conv *)c;
    for (size_t i = 0; i < w->n; i++) w->msgs[i].tool_calls = w->calls[i].n ? w->calls[i].calls : NULL;
    *n = c->n; return c->msgs;
}

const char *lmq_conv_last_answer(const lmq_conv *c) {
    for (size_t i = c->n; i > 0; i--) if (c->msgs[i - 1].role && !strcmp(c->msgs[i - 1].role, "assistant")) return c->msgs[i - 1].content;
    return NULL;
}

static char *trim_dup(const char *s, size_t n) {
    while (n && (*s == ' ' || *s == '\n' || *s == '\t' || *s == '\r')) { s++; n--; }
    while (n && (s[n - 1] == ' ' || s[n - 1] == '\n' || s[n - 1] == '\t' || s[n - 1] == '\r')) n--;
    return strndup(s, n);
}

int lmq_agent_add_reply(lmq_conv *c, const lmq_agent *a, const char *reply, char *err, size_t en) {
    const char *think_end = strstr(reply, "</think>");
    char *reasoning = NULL, *answer;
    if (think_end) { reasoning = trim_dup(reply, (size_t)(think_end - reply)); answer = trim_dup(think_end + 8, strlen(think_end + 8)); }
    else answer = trim_dup(reply, strlen(reply));
    lmq_parsed_call *calls = NULL; char *before = NULL;
    int n = lmq_chat_parse_tool_calls(answer, strlen(answer), (const char *const *)a->schemas, a->n_schemas, &calls, &before, err, en);
    lmq_chat_msg *m = push(c);
    m->role = own(c, strdup("assistant"));
    if (reasoning) m->reasoning = own(c, reasoning);
    if (n <= 0) {        /* plain answer, or a malformed call kept as text */
        m->content = own(c, answer);
        if (n == 0) lmq_chat_free_calls(calls, 0, before); else free(before);
        return n;
    }
    m->content = own(c, trim_dup(before, strlen(before))); free(answer);
    const int cap = a->max_calls_per_reply ? a->max_calls_per_reply : 8;
    const size_t ai = c->n - 1;                              /* index of the assistant message; pointers into the arrays move on push */
    c->calls[ai].calls = calloc((size_t)n, sizeof *c->calls[ai].calls);
    for (int i = 0; i < n; i++) {
        char idb[32]; snprintf(idb, sizeof idb, "call_%zu", ++c->next_call_id);
        lmq_chat_tool_call *tc = &c->calls[ai].calls[i];
        tc->id = own(c, strdup(idb)); tc->name = own(c, strdup(calls[i].name)); tc->arguments = own(c, strdup(calls[i].arguments)); c->calls[ai].n++;
    }
    for (int i = 0; i < n; i++) {
        char *res; bool bad;
        if (i >= cap) { res = strdup("Error: too many tool calls in one reply; this call was not run"); bad = true; }
        else if (a->approve && !a->approve(a->approve_ctx, calls[i].name, calls[i].arguments)) { res = strdup("The user declined to run this tool."); bad = true; }
        else res = lmq_toolset_call(a->tools, calls[i].name, calls[i].arguments, &bad);
        if (a->on_tool) a->on_tool(a->event_ctx, calls[i].name, calls[i].arguments, res, bad);
        lmq_chat_msg *tm = push(c); tm->role = own(c, strdup("tool")); tm->content = own(c, res); tm->tool_call_id = c->calls[ai].calls[i].id;
    }
    /* the message array may have been reallocated while pushing: reattach each assistant message's call list */
    for (size_t i = 0; i < c->n; i++) { c->msgs[i].tool_calls = c->calls[i].n ? c->calls[i].calls : NULL; c->msgs[i].n_tool_calls = c->calls[i].n; }
    lmq_chat_free_calls(calls, n, before);
    return n;
}
