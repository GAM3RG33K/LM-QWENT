#ifndef LMQ_HTTP_H
#define LMQ_HTTP_H

#include <stdbool.h>
#include <stddef.h>

/* Minimal blocking HTTP(S) client (NSURLSession). Only http and https URLs, a hard timeout, a
 * byte cap on the response body (the transfer is cancelled when it is exceeded), a limited
 * number of redirects, and a redirect-time check that refuses to be sent to loopback or
 * private addresses unless allowed. */
typedef struct {
    int status;
    char *body;                 /* malloc'd, NUL-terminated; free with lmq_http_free */
    size_t body_len;
    bool truncated;             /* the body exceeded max_bytes and was cut */
    char content_type[160];
    char session_id[160];       /* value of the Mcp-Session-Id response header when present */
    char location[512];         /* Location header of a redirect that was not followed */
} lmq_http_response;

/* headers: NULL-terminated array of "Name: value" lines, or NULL. Returns true when an HTTP
 * response was received (any status); false on transport errors, with a message in err. */
bool lmq_http_request(const char *method, const char *url, const char *const *headers, const char *body, size_t body_len,
                      int timeout_seconds, size_t max_bytes, bool allow_private, lmq_http_response *out, char *err, size_t err_size);
void lmq_http_free(lmq_http_response *r);

/* true when the URL's host resolves to a loopback, link-local, private (RFC 1918, unique local) or
 * unspecified address; also true when it does not resolve at all (treat as unsafe). */
bool lmq_http_url_is_private(const char *url);

#endif
