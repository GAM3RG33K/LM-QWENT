#import <Foundation/Foundation.h>
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "http.h"
#include "tools_internal.h"

static char *url_encode(const char *s) {
    size_t n = strlen(s); char *o = malloc(n * 3 + 1), *p = o;
    for (size_t i = 0; i < n; i++) { unsigned char c = (unsigned char)s[i]; if (isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') *p++ = (char)c; else p += sprintf(p, "%%%02X", c); }
    *p = 0; return o;
}

static void clip(char *s, size_t n) { if (strlen(s) > n) { size_t k = n; while (k > 0 && ((unsigned char)s[k] & 0xc0) == 0x80) k--; s[k] = 0; strcat(s, "..."); } }

static int tool_web_search(void *ctx, const lmq_json *args, char **res, char *err, size_t en) {
    lmq_toolset *t = ctx; const lmq_tools_config *cfg = lmq_toolset_config(t); size_t l;
    const char *q = lmq_json_string(lmq_json_get(args, "query"), &l);
    if (!l || l > 500) { snprintf(err, en, "query must be 1 to 500 characters"); return 1; }
    const lmq_json *nj = lmq_json_get(args, "max_results"); int want = nj ? (int)lmq_json_number(nj) : 5; if (want < 1) want = 1; if (want > 10) want = 10;
    char *enc = url_encode(q); size_t ul = strlen(cfg->searxng_url) + l * 3 + 64; char *url = malloc(ul);
    snprintf(url, ul, "%s%ssearch?q=%s&format=json", cfg->searxng_url, cfg->searxng_url[strlen(cfg->searxng_url) - 1] == '/' ? "" : "/", enc); free(enc);
    static const char *hdr[] = { "Accept: application/json", NULL };
    lmq_http_response r; bool ok = lmq_http_request("GET", url, hdr, NULL, 0, cfg->timeout_seconds, 1u << 20, true /* the instance is configured by the user */, &r, err, en); free(url);
    if (!ok) return 1;
    if (r.status != 200) { snprintf(err, en, "search server answered HTTP %d%s", r.status, r.status == 403 ? " (is the json format enabled in its settings?)" : ""); lmq_http_free(&r); return 1; }
    lmq_json *j = lmq_json_parse(r.body, r.body_len, err, en); lmq_http_free(&r);
    if (!j) { return 1; }
    const lmq_json *rs = lmq_json_get(j, "results");
    if (!rs || lmq_json_get_type(rs) != LMQ_JSON_ARRAY) { lmq_json_free(j); snprintf(err, en, "unexpected search response"); return 1; }
    size_t cap = 8192, n = 0; char *out = malloc(cap); int got = 0;
    for (size_t i = 0; i < lmq_json_size(rs) && got < want && out; i++) {
        const lmq_json *it = lmq_json_at(rs, i); const lmq_json *ti = lmq_json_get(it, "title"), *ur = lmq_json_get(it, "url"), *co = lmq_json_get(it, "content");
        if (!ur || lmq_json_get_type(ur) != LMQ_JSON_STRING) continue;
        char title[200] = "", snippet[360] = ""; size_t ll;
        if (ti && lmq_json_get_type(ti) == LMQ_JSON_STRING) { snprintf(title, sizeof title, "%s", lmq_json_string(ti, &ll)); clip(title, 150); }
        if (co && lmq_json_get_type(co) == LMQ_JSON_STRING) { snprintf(snippet, sizeof snippet, "%s", lmq_json_string(co, &ll)); clip(snippet, 300); }
        if (n + 1200 > cap) { cap *= 2; char *x = realloc(out, cap); if (!x) break; out = x; }
        n += (size_t)snprintf(out + n, cap - n, "%d. %s\n   %s\n   %s\n", got + 1, title, lmq_json_string(ur, &ll), snippet); got++;
    }
    lmq_json_free(j); if (!out) { snprintf(err, en, "out of memory"); return 1; }
    if (!got) strcpy(out, "No results.");
    *res = out; return 0;
}

/* crude HTML to text: drops script/style/head, tags; decodes the common entities; collapses whitespace */
static char *html_to_text(const char *h, size_t n) {
    char *o = malloc(n + 1); size_t k = 0; bool ws = true, skip = false;
    for (size_t i = 0; i < n; i++) {
        if (h[i] == '<') {
            size_t j = i + 1; while (j < n && h[j] != '>') j++;
            char nm[16] = {0}; size_t q = i + 1, m = 0; if (q < n && h[q] == '/') q++; while (q < j && m < 15 && isalpha((unsigned char)h[q])) nm[m++] = (char)tolower((unsigned char)h[q++]);
            bool closing = i + 1 < n && h[i + 1] == '/';
            if (!strcmp(nm, "script") || !strcmp(nm, "style") || !strcmp(nm, "head") || !strcmp(nm, "noscript")) skip = !closing;
            if (!strcmp(nm, "p") || !strcmp(nm, "br") || !strcmp(nm, "div") || !strcmp(nm, "li") || !strcmp(nm, "tr") || !strncmp(nm, "h", 1)) { if (k && o[k - 1] != '\n' && !skip) o[k++] = '\n'; ws = true; }
            i = j; continue;
        }
        if (skip) continue;
        if (h[i] == '&') {
            static const struct { const char *e; const char *r; } ent[] = { {"&amp;", "&"}, {"&lt;", "<"}, {"&gt;", ">"}, {"&quot;", "\""}, {"&#39;", "'"}, {"&nbsp;", " "}, {"&apos;", "'"} };
            bool hit = false; for (size_t e = 0; e < sizeof ent / sizeof *ent; e++) { size_t el = strlen(ent[e].e); if (i + el <= n && !strncmp(h + i, ent[e].e, el)) { o[k++] = ent[e].r[0]; i += el - 1; hit = true; ws = false; break; } }
            if (hit) continue;
        }
        unsigned char c = (unsigned char)h[i];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { if (!ws) { o[k++] = ' '; ws = true; } }
        else { o[k++] = (char)c; ws = false; }
    }
    o[k] = 0; return o;
}

static int tool_fetch_url(void *ctx, const lmq_json *args, char **res, char *err, size_t en) {
    lmq_toolset *t = ctx; const lmq_tools_config *cfg = lmq_toolset_config(t); size_t l;
    const char *url = lmq_json_string(lmq_json_get(args, "url"), &l); if (l > 2000) { snprintf(err, en, "URL too long"); return 1; }
    static const char *hdr[] = { "Accept: text/html, text/plain, application/json;q=0.9, */*;q=0.1", "User-Agent: lmq-tools/1.0", NULL };
    lmq_http_response r; if (!lmq_http_request("GET", url, hdr, NULL, 0, cfg->timeout_seconds, 524288, cfg->allow_private_network, &r, err, en)) return 1;
    if (r.status < 200 || r.status >= 300) { snprintf(err, en, "server answered HTTP %d%s%s", r.status, r.location[0] ? ", Location: " : "", r.location); lmq_http_free(&r); return 1; }
    bool html = strstr(r.content_type, "html") != NULL, text = html || strstr(r.content_type, "text/") || strstr(r.content_type, "json") || strstr(r.content_type, "xml") || !r.content_type[0];
    if (!text) { snprintf(err, en, "content type %s is not text", r.content_type); lmq_http_free(&r); return 1; }
    char *out = html ? html_to_text(r.body, r.body_len) : strndup(r.body, r.body_len);
    if (html && out) {        /* the page title (inside <head>, which the text drops) and a note for pages that need JavaScript */
        char title[300] = ""; const char *a = strcasestr(r.body, "<title"); if (a) { a = strchr(a, '>'); const char *b = a ? strcasestr(a, "</title>") : NULL; if (a && b && b - a - 1 < 299) { snprintf(title, sizeof title, "%.*s", (int)(b - a - 1), a + 1); } }
        size_t vis = 0; for (const char *c = out; *c; c++) if (!isspace((unsigned char)*c)) vis++;
        size_t need = strlen(out) + strlen(title) + 200; char *x = malloc(need);
        if (x) { snprintf(x, need, "%s%s%s%s", title[0] ? "Title: " : "", title, title[0] ? "\n\n" : "", vis < 8 ? "[the page has almost no text without JavaScript; try another source or a search]" : out); free(out); out = x; }
    }
    if (r.truncated && out) { size_t k = strlen(out); char *x = realloc(out, k + 48); if (x) { out = x; strcpy(out + k, "\n[page cut at 512 KiB]"); } }
    lmq_http_free(&r); if (!out) { snprintf(err, en, "out of memory"); return 1; }
    *res = out; return 0;
}

bool lmq_tools_add_net(lmq_toolset *t) {
    const lmq_tools_config *cfg = lmq_toolset_config(t); bool ok = true;
    if (cfg->searxng_url) ok = ok && lmq_toolset_add(t, "web_search", "Search the web and return the top results with titles, URLs and snippets.",
        "{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\",\"description\":\"Search query\"},\"max_results\":{\"type\":\"integer\",\"description\":\"1 to 10 (default 5)\"}},\"required\":[\"query\"]}", tool_web_search, t, NULL);
    ok = ok && lmq_toolset_add(t, "fetch_url", "Download a web page or text document over http(s) and return its text (HTML is converted to plain text; large pages are cut).",
        "{\"type\":\"object\",\"properties\":{\"url\":{\"type\":\"string\",\"description\":\"The http or https URL\"}},\"required\":[\"url\"]}", tool_fetch_url, t, NULL);
    return ok;
}
