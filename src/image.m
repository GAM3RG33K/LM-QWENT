#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <AVFoundation/AVFoundation.h>
#import <ImageIO/ImageIO.h>
#include <stdlib.h>
#include <math.h>
#include "vision.h"

/* Decodes any ImageIO format to RGB8. Transparent pixels are composited on white
 * (what PIL's convert("RGB") does not do, but a black background would hide dark
 * text; callers wanting PIL behaviour can pre-flatten). */
uint8_t *lmq_image_decode(const void *data, size_t n, int *w, int *h) {
    @autoreleasepool {
        CFDataRef cd = CFDataCreate(NULL, data, (CFIndex)n);
        if (!cd) return NULL;
        CGImageSourceRef src = CGImageSourceCreateWithData(cd, NULL);
        CFRelease(cd);
        if (!src) return NULL;
        if (CGImageSourceGetCount(src) < 1) { CFRelease(src); return NULL; }
        /* apply EXIF orientation like a viewer */
        NSDictionary *opts = @{(id)kCGImageSourceCreateThumbnailWithTransform: @YES,
                               (id)kCGImageSourceCreateThumbnailFromImageAlways: @YES,
                               (id)kCGImageSourceThumbnailMaxPixelSize: @16384};
        CGImageRef img = CGImageSourceCreateThumbnailAtIndex(src, 0, (__bridge CFDictionaryRef)opts);
        if (!img) img = CGImageSourceCreateImageAtIndex(src, 0, NULL);
        CFRelease(src);
        if (!img) return NULL;
        size_t iw = CGImageGetWidth(img), ih = CGImageGetHeight(img);
        if (!iw || !ih || iw > 16384 || ih > 16384) { CGImageRelease(img); return NULL; }
        uint8_t *rgba = calloc(iw * ih, 4);
        uint8_t *rgb = malloc(iw * ih * 3);
        if (!rgba || !rgb) { free(rgba); free(rgb); CGImageRelease(img); return NULL; }
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGContextRef ctx = CGBitmapContextCreate(rgba, iw, ih, 8, iw * 4, cs,
                                                 kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
        CGColorSpaceRelease(cs);
        if (!ctx) { free(rgba); free(rgb); CGImageRelease(img); return NULL; }
        CGContextSetRGBFillColor(ctx, 1, 1, 1, 1);
        CGContextFillRect(ctx, CGRectMake(0, 0, iw, ih));
        CGContextDrawImage(ctx, CGRectMake(0, 0, iw, ih), img);
        CGContextRelease(ctx);
        CGImageRelease(img);
        for (size_t i = 0; i < iw * ih; i++) {
            rgb[i * 3] = rgba[i * 4];
            rgb[i * 3 + 1] = rgba[i * 4 + 1];
            rgb[i * 3 + 2] = rgba[i * 4 + 2];
        }
        free(rgba);
        *w = (int)iw;
        *h = (int)ih;
        return rgb;
    }
}

static uint8_t *cg_to_rgb(CGImageRef img, int *w, int *h) {
    size_t iw = CGImageGetWidth(img), ih = CGImageGetHeight(img);
    if (!iw || !ih || iw > 16384 || ih > 16384) return NULL;
    uint8_t *rgba = calloc(iw * ih, 4), *rgb = malloc(iw * ih * 3);
    if (!rgba || !rgb) { free(rgba); free(rgb); return NULL; }
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate(rgba, iw, ih, 8, iw * 4, cs, kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
    CGColorSpaceRelease(cs);
    if (!ctx) { free(rgba); free(rgb); return NULL; }
    CGContextSetRGBFillColor(ctx, 1, 1, 1, 1);
    CGContextFillRect(ctx, CGRectMake(0, 0, iw, ih));
    CGContextDrawImage(ctx, CGRectMake(0, 0, iw, ih), img);
    CGContextRelease(ctx);
    for (size_t i = 0; i < iw * ih; i++) { rgb[i * 3] = rgba[i * 4]; rgb[i * 3 + 1] = rgba[i * 4 + 1]; rgb[i * 3 + 2] = rgba[i * 4 + 2]; }
    free(rgba);
    *w = (int)iw; *h = (int)ih;
    return rgb;
}

bool lmq_video_info(const char *path, int *w, int *h, double *fps, int *total) {
    @autoreleasepool {
        AVURLAsset *asset = [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:path]] options:nil];
        NSArray<AVAssetTrack *> *tr = [asset tracksWithMediaType:AVMediaTypeVideo];
        if (tr.count < 1) return false;
        AVAssetTrack *t = tr[0];
        CGSize sz = CGSizeApplyAffineTransform(t.naturalSize, t.preferredTransform);
        double rate = t.nominalFrameRate, dur = CMTimeGetSeconds(asset.duration);
        if (rate <= 0 || dur <= 0) return false;
        *w = (int)fabs(sz.width); *h = (int)fabs(sz.height); *fps = rate; *total = (int)lround(dur * rate);
        return *w > 0 && *h > 0 && *total > 0;
    }
}

uint8_t **lmq_video_frames(const char *path, int n, int w, int h, double *fps_out, int *total_out) {
    @autoreleasepool {
        int sw, sh, total; double fps;
        if (n < 1 || !lmq_video_info(path, &sw, &sh, &fps, &total)) return NULL;
        AVURLAsset *asset = [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:path]] options:nil];
        AVAssetImageGenerator *gen = [AVAssetImageGenerator assetImageGeneratorWithAsset:asset];
        gen.appliesPreferredTrackTransform = YES;
        gen.requestedTimeToleranceBefore = kCMTimeZero;
        gen.requestedTimeToleranceAfter = kCMTimeZero;
        uint8_t **out = calloc((size_t)n, sizeof *out);
        if (!out) return NULL;
        const double step = n > 1 ? (double)(total - 1) / (n - 1) : 0.0;
        for (int i = 0; i < n; i++) {
            int idx = (int)nearbyint(i * step);
            NSError *err = nil;
            CGImageRef cg = [gen copyCGImageAtTime:CMTimeMakeWithSeconds((idx + 0.25) / fps, 600) actualTime:NULL error:&err];
            int fw, fh; uint8_t *rgb = cg ? cg_to_rgb(cg, &fw, &fh) : NULL;
            if (cg) CGImageRelease(cg);
            uint8_t *res = rgb ? malloc((size_t)w * h * 3) : NULL;
            if (!res || !lmq_vision_resize_rgb(rgb, fw, fh, w, h, res)) { free(rgb); free(res); for (int k = 0; k < i; k++) free(out[k]); free(out); return NULL; }
            free(rgb);
            out[i] = res;
        }
        if (fps_out) *fps_out = fps;
        if (total_out) *total_out = total;
        return out;
    }
}
