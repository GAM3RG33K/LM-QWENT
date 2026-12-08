#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#include <stdlib.h>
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
