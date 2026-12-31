/* The two pieces of ARM work that are too slow in numpy. bcnn_driver.py
 * compiles this file on the board when it is imported, and uses numpy if that
 * is not possible. One beat is 16 bytes: channels 0..15 of one pixel. */
#include <stdint.h>
#include <string.h>

typedef struct { int8_t c[16]; } beat;

static inline beat max3(beat a, beat b, beat d)
{
    for (int k = 0; k < 16; k++) {
        int8_t m = a.c[k] > b.c[k] ? a.c[k] : b.c[k];
        a.c[k] = m > d.c[k] ? m : d.c[k];
    }
    return a;
}

/* Writes one beat per pixel: codes[pixel] in channels 0 and 1, the rest 0. */
void write_image(const uint8_t *pixels, int32_t count, const uint16_t *codes, uint8_t *out)
{
    for (int32_t i = 0; i < count; i++) {
        uint64_t line[2] = { codes[pixels[i]], 0 };
        memcpy(out + 16 * (int64_t)i, line, 16);
    }
#ifdef __aarch64__
    __asm__ volatile("dsb sy" ::: "memory");   /* finish the writes before a DMA starts */
#endif
}

/* Copies map rows first..last-1. rows[r] is the address of row r. */
void copy_rows(const beat *const *rows, int32_t first, int32_t last, int32_t columns, beat *out)
{
    for (int32_t r = first; r < last; r++)
        memcpy(out + (int64_t)r * columns, rows[r], sizeof(beat) * columns);
}

/* 3x3 max pooling with stride 2 and no padding, for output rows first..last-1. */
void pool_rows(const beat *const *rows, int32_t first, int32_t last, int32_t columns, beat *out)
{
    int32_t width = (columns - 3) / 2 + 1;
    for (int32_t r = first; r < last; r++) {
        const beat *a = rows[2 * r], *b = rows[2 * r + 1], *c = rows[2 * r + 2];
        beat *o = out + (int64_t)r * width;
        beat left = max3(a[0], b[0], c[0]);
        for (int32_t x = 0; x < width; x++) {
            beat middle = max3(a[2 * x + 1], b[2 * x + 1], c[2 * x + 1]);
            beat right = max3(a[2 * x + 2], b[2 * x + 2], c[2 * x + 2]);
            o[x] = max3(left, middle, right);
            left = right;
        }
    }
}
