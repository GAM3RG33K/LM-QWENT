#import <Foundation/Foundation.h>
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>

#include "http.h"

static bool addr_private(const struct sockaddr *sa) {
    if (sa->sa_family == AF_INET) {
        uint32_t a = ntohl(((const struct sockaddr_in *)sa)->sin_addr.s_addr);
        return (a >> 24) == 127 || (a >> 24) == 10 || (a >> 20) == 0xac1 || (a >> 16) == 0xc0a8 || (a >> 16) == 0xa9fe || a == 0 || (a >> 22) == 0x191 /* 100.64/10 */;
    }
    if (sa->sa_family == AF_INET6) {
        const unsigned char *b = ((const struct sockaddr_in6 *)sa)->sin6_addr.s6_addr;
        bool loop = true; for (int i = 0; i < 15; i++) if (b[i]) loop = false; if (loop && (b[15] == 1 || b[15] == 0)) return true;
        if ((b[0] & 0xfe) == 0xfc || (b[0] == 0xfe && (b[1] & 0xc0) == 0x80)) return true;       /* unique local, link local */
        static const unsigned char mapped[12] = { 0,0,0,0,0,0,0,0,0,0,0xff,0xff };
        if (!memcmp(b, mapped, 12)) { struct sockaddr_in v4 = { .sin_family = AF_INET }; memcpy(&v4.sin_addr, b + 12, 4); return addr_private((struct sockaddr *)&v4); }
        return false;
    }
    return true;
}

bool lmq_http_url_is_private(const char *url) {
    @autoreleasepool {
        NSURL *u = [NSURL URLWithString:@(url)]; NSString *host = u.host;
        if (!host.length) return true;
        struct addrinfo hints = { .ai_family = AF_UNSPEC, .ai_socktype = SOCK_STREAM }, *res = NULL;
        if (getaddrinfo(host.UTF8String, NULL, &hints, &res) != 0 || !res) return true;
        bool priv = false; for (struct addrinfo *a = res; a; a = a->ai_next) if (addr_private(a->ai_addr)) priv = true;
        freeaddrinfo(res); return priv;
    }
}

@interface LmqDelegate : NSObject <NSURLSessionDataDelegate, NSURLSessionTaskDelegate>
@property (nonatomic) NSMutableData *data;
@property (nonatomic) size_t maxBytes;
@property (nonatomic) BOOL allowPrivate, truncated, redirectBlocked;
@property (nonatomic) int redirects;
@property (nonatomic) NSHTTPURLResponse *response;
@property (nonatomic) NSError *error;
@property (nonatomic) dispatch_semaphore_t done;
@end

@implementation LmqDelegate
- (void)URLSession:(NSURLSession *)s dataTask:(NSURLSessionDataTask *)t didReceiveResponse:(NSURLResponse *)r completionHandler:(void (^)(NSURLSessionResponseDisposition))h {
    self.response = (NSHTTPURLResponse *)r; h(NSURLSessionResponseAllow);
}
- (void)URLSession:(NSURLSession *)s dataTask:(NSURLSessionDataTask *)t didReceiveData:(NSData *)d {
    size_t room = self.maxBytes > self.data.length ? self.maxBytes - self.data.length : 0;
    if (d.length > room) { [self.data appendData:[d subdataWithRange:NSMakeRange(0, room)]]; self.truncated = YES; [t cancel]; }
    else [self.data appendData:d];
}
- (void)URLSession:(NSURLSession *)s task:(NSURLSessionTask *)t willPerformHTTPRedirection:(NSHTTPURLResponse *)r newRequest:(NSURLRequest *)req completionHandler:(void (^)(NSURLRequest *))h {
    NSString *scheme = req.URL.scheme.lowercaseString;
    BOOL ok = ([scheme isEqualToString:@"http"] || [scheme isEqualToString:@"https"]) && ++self.redirects <= 5 && (self.allowPrivate || !lmq_http_url_is_private(req.URL.absoluteString.UTF8String));
    if (!ok) { self.redirectBlocked = YES; self.response = r; }
    h(ok ? req : nil);
}
- (void)URLSession:(NSURLSession *)s task:(NSURLSessionTask *)t didCompleteWithError:(NSError *)e {
    if (!(self.truncated && e.code == NSURLErrorCancelled)) self.error = e;
    dispatch_semaphore_signal(self.done);
}
@end

bool lmq_http_request(const char *method, const char *url, const char *const *headers, const char *body, size_t body_len,
                      int timeout_seconds, size_t max_bytes, bool allow_private, lmq_http_response *out, char *err, size_t en) {
    memset(out, 0, sizeof *out);
    @autoreleasepool {
        NSURL *u = [NSURL URLWithString:@(url)]; NSString *scheme = u.scheme.lowercaseString;
        if (!u || (![scheme isEqualToString:@"http"] && ![scheme isEqualToString:@"https"])) { snprintf(err, en, "only http and https URLs are supported"); return false; }
        if (!allow_private && lmq_http_url_is_private(url)) { snprintf(err, en, "address is private or does not resolve; refused"); return false; }
        NSMutableURLRequest *rq = [NSMutableURLRequest requestWithURL:u]; rq.HTTPMethod = @(method); rq.timeoutInterval = timeout_seconds;
        for (size_t i = 0; headers && headers[i]; i++) { NSString *h = @(headers[i]); NSRange c = [h rangeOfString:@":"]; if (c.location == NSNotFound) continue; [rq setValue:[[h substringFromIndex:c.location + 1] stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet] forHTTPHeaderField:[h substringToIndex:c.location]]; }
        if (body) rq.HTTPBody = [NSData dataWithBytes:body length:body_len];
        NSURLSessionConfiguration *cfg = NSURLSessionConfiguration.ephemeralSessionConfiguration; cfg.timeoutIntervalForRequest = timeout_seconds; cfg.timeoutIntervalForResource = timeout_seconds; cfg.HTTPCookieStorage = nil;
        LmqDelegate *d = [LmqDelegate new]; d.data = [NSMutableData data]; d.maxBytes = max_bytes; d.allowPrivate = allow_private; d.done = dispatch_semaphore_create(0);
        NSURLSession *session = [NSURLSession sessionWithConfiguration:cfg delegate:d delegateQueue:nil];
        NSURLSessionDataTask *task = [session dataTaskWithRequest:rq]; [task resume];
        if (dispatch_semaphore_wait(d.done, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(timeout_seconds + 5) * NSEC_PER_SEC)) != 0) { [task cancel]; [session invalidateAndCancel]; snprintf(err, en, "request timed out"); return false; }
        [session finishTasksAndInvalidate];
        if (d.error && !d.response) { snprintf(err, en, "%s", d.error.localizedDescription.UTF8String); return false; }
        if (!d.response) { snprintf(err, en, "no response"); return false; }
        out->status = (int)d.response.statusCode; out->truncated = d.truncated;
        out->body_len = d.data.length; out->body = malloc(out->body_len + 1); if (!out->body) { snprintf(err, en, "out of memory"); return false; }
        memcpy(out->body, d.data.bytes, out->body_len); out->body[out->body_len] = 0;
        NSString *ct = d.response.allHeaderFields[@"Content-Type"] ?: d.response.allHeaderFields[@"content-type"]; if (ct) snprintf(out->content_type, sizeof out->content_type, "%s", ct.UTF8String);
        for (NSString *k in d.response.allHeaderFields) { if ([k.lowercaseString isEqualToString:@"mcp-session-id"]) snprintf(out->session_id, sizeof out->session_id, "%s", [d.response.allHeaderFields[k] UTF8String]); if ([k.lowercaseString isEqualToString:@"location"]) snprintf(out->location, sizeof out->location, "%s", [d.response.allHeaderFields[k] UTF8String]); }
        if (d.redirectBlocked) { snprintf(err, en, "redirect to a refused address or too many redirects"); lmq_http_free(out); return false; }
    }
    return true;
}

void lmq_http_free(lmq_http_response *r) { free(r->body); r->body = NULL; r->body_len = 0; }
