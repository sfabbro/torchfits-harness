/* Differential test: word-wise RICE decoders vs the byte-wise reference. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

int ref_rdecomp(unsigned char *, int, unsigned int *, int, int);
int ref_rdecomp_short(unsigned char *, int, unsigned short *, int, int);
int ref_rdecomp_byte(unsigned char *, int, unsigned char *, int, int);
int fits_rdecomp(unsigned char *, int, unsigned int *, int, int);
int fits_rdecomp_short(unsigned char *, int, unsigned short *, int, int);
int fits_rdecomp_byte(unsigned char *, int, unsigned char *, int, int);
int fits_rcomp(int a[], int nx, unsigned char *c, int clen, int nblock);
int fits_rcomp_short(short a[], int nx, unsigned char *c, int clen, int nblock);
int fits_rcomp_byte(signed char a[], int nx, unsigned char *c, int clen, int nblock);

static char msgs[1 << 16];
static size_t msglen;
void ffpmsg(const char *m)
{
    size_t n = strlen(m);
    if (msglen + n + 2 < sizeof msgs) {
        memcpy(msgs + msglen, m, n);
        msglen += n;
        msgs[msglen++] = '\n';
    }
}

static uint64_t rng = 88172645463325252ULL;
static uint64_t next(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return rng;
}

static long cases, failures;

/* Decode `c` with both decoders at width bsize and compare everything. */
static void compare(unsigned char *c, int clen, int nx, int nblock, int bsize, const char *what)
{
    size_t outbytes = (size_t)(nx > 0 ? nx : 0) * bsize + 8;
    unsigned char *a = malloc(outbytes), *b = malloc(outbytes);
    unsigned char *ca = malloc(clen > 0 ? clen : 1), *cb = malloc(clen > 0 ? clen : 1);
    char ma[sizeof msgs];
    size_t la;
    int ra, rb;
    memset(a, 0xA5, outbytes);
    memset(b, 0xA5, outbytes);
    if (clen > 0) {
        memcpy(ca, c, clen);
        memcpy(cb, c, clen);
    }
    msglen = 0;
    if (bsize == 4) ra = ref_rdecomp(ca, clen, (unsigned int *)a, nx, nblock);
    else if (bsize == 2) ra = ref_rdecomp_short(ca, clen, (unsigned short *)a, nx, nblock);
    else ra = ref_rdecomp_byte(ca, clen, a, nx, nblock);
    memcpy(ma, msgs, msglen);
    la = msglen;
    msglen = 0;
    if (bsize == 4) rb = fits_rdecomp(cb, clen, (unsigned int *)b, nx, nblock);
    else if (bsize == 2) rb = fits_rdecomp_short(cb, clen, (unsigned short *)b, nx, nblock);
    else rb = fits_rdecomp_byte(cb, clen, b, nx, nblock);
    cases++;
    if (ra != rb || la != msglen || memcmp(ma, msgs, la) != 0 || memcmp(a, b, outbytes) != 0 ||
        (clen > 0 && memcmp(cb, c, clen) != 0)) {
        if (failures++ < 10) {
            size_t k = 0;
            while (k < outbytes && a[k] == b[k]) k++;
            fprintf(stderr, "MISMATCH %s bsize=%d clen=%d nx=%d nblock=%d: rc %d/%d msgs %zu/%zu first diff byte %zu\n",
                    what, bsize, clen, nx, nblock, ra, rb, la, msglen, k);
        }
    }
    free(a);
    free(b);
    free(ca);
    free(cb);
}

static int encode(const int *v, int nx, int bsize, int nblock, unsigned char *c, int cap)
{
    int k, n;
    if (bsize == 4) {
        int *t = malloc(sizeof(int) * (nx ? nx : 1));
        memcpy(t, v, sizeof(int) * nx);
        n = fits_rcomp(t, nx, c, cap, nblock);
        free(t);
    } else if (bsize == 2) {
        short *t = malloc(sizeof(short) * (nx ? nx : 1));
        for (k = 0; k < nx; k++) t[k] = (short)v[k];
        n = fits_rcomp_short(t, nx, c, cap, nblock);
        free(t);
    } else {
        signed char *t = malloc(nx ? nx : 1);
        for (k = 0; k < nx; k++) t[k] = (signed char)v[k];
        n = fits_rcomp_byte(t, nx, c, cap, nblock);
        free(t);
    }
    return n;
}

static void fill(int *v, int nx, int bsize, int kind)
{
    int k;
    long range = bsize == 4 ? 0x7fffffffL : bsize == 2 ? 32767 : 127;
    long base = (long)(next() % (2 * range + 1)) - range;
    for (k = 0; k < nx; k++) {
        long x;
        switch (kind) {
            case 0: x = base; break;                                          /* constant */
            case 1: x = base + (long)(next() % 3) - 1; break;                 /* tiny noise */
            case 2: x = base + (long)(next() % 201) - 100; break;             /* small noise */
            case 3: x = (long)(next() % (2 * range + 1)) - range; break;      /* full range */
            case 4: x = ((k / 32) % 2) ? base : (long)(next() % (2 * range + 1)) - range; break;
            case 5: x = (k % 2) ? range : -range - 1; break;                  /* extremes */
            case 6: x = base + (long)((next() % 2001) - 1000) * (long)((next() % 50) + 1); break;
            case 7: x = (long)(k * 37) % (range + 1); break;                  /* ramp */
            default: x = base + (long)(next() % 7) - 3 +                       /* spikes */
                         ((next() % 41) == 0 ? (long)(next() % (range + 1)) : 0); break;
        }
        if (x > range) x = range;
        if (x < -range - 1) x = -range - 1;
        v[k] = (int)x;
    }
}

int main(int argc, char **argv)
{
    long fuzz = argc > 1 ? atol(argv[1]) : 200000;
    static const int nblocks[] = {32, 16, 1, 7, 64, 33};
    static const int sizes[] = {0, 1, 2, 31, 32, 33, 100, 1024, 4097};
    int bsize, kind, si, bi;
    unsigned char *c = malloc(1 << 20);
    int *v = malloc(sizeof(int) * 8192);
    long t;

    /* Valid streams: whole, every prefix (or a sample), trailing bytes. */
    for (bsize = 1; bsize <= 4; bsize *= 2)
        for (kind = 0; kind < 9; kind++)
            for (si = 0; si < (int)(sizeof sizes / sizeof sizes[0]); si++)
                for (bi = 0; bi < (int)(sizeof nblocks / sizeof nblocks[0]); bi++) {
                    int nx = sizes[si], nblock = nblocks[bi], n, p, step;
                    fill(v, nx, bsize, kind);
                    n = encode(v, nx, bsize, nblock, c, 1 << 20);
                    if (n < 0) {
                        fprintf(stderr, "encode failed bsize=%d nx=%d\n", bsize, nx);
                        return 2;
                    }
                    compare(c, n, nx, nblock, bsize, "valid");
                    step = n > 600 ? n / 300 : 1;
                    for (p = 0; p < n; p += step) compare(c, p, nx, nblock, bsize, "prefix");
                    for (p = 1; p <= 3; p++) {
                        c[n + p - 1] = (unsigned char)next();
                        compare(c, n + p, nx, nblock, bsize, "trailing");
                    }
                    /* the round trip itself (nx = 0 streams carry no bit
                       stream: both decoders reject them, checked above) */
                    if (nx > 0) {
                        unsigned char *out = malloc((size_t)(nx ? nx : 1) * 4);
                        int k, rc;
                        msglen = 0;
                        if (bsize == 4) rc = fits_rdecomp(c, n, (unsigned int *)out, nx, nblock);
                        else if (bsize == 2) rc = fits_rdecomp_short(c, n, (unsigned short *)out, nx, nblock);
                        else rc = fits_rdecomp_byte(c, n, out, nx, nblock);
                        for (k = 0; k < nx && rc == 0; k++) {
                            long got = bsize == 4 ? (long)(int)((unsigned int *)out)[k]
                                     : bsize == 2 ? (long)(short)((unsigned short *)out)[k]
                                     : (long)(signed char)out[k];
                            if (got != v[k]) rc = -1;
                        }
                        cases++;
                        if (rc != 0 && failures++ < 10)
                            fprintf(stderr, "ROUNDTRIP bsize=%d kind=%d nx=%d nblock=%d rc=%d\n", bsize, kind, nx, nblock, rc);
                        free(out);
                    }
                }

    /* Corrupt and random input. */
    for (t = 0; t < fuzz; t++) {
        int clen = (int)(next() % 300), nx = (int)(next() % 400), k;
        int nblock = (int)(next() % 8) == 0 ? (int)(next() % 3) - 1 : nblocks[next() % 6];
        int mode = (int)(next() % 4);
        bsize = 1 << (next() % 3);
        for (k = 0; k < clen; k++) {
            uint64_t r = next();
            c[k] = mode == 0 ? (unsigned char)r
                 : mode == 1 ? (unsigned char)((r % 8) ? 0 : r >> 8)
                 : mode == 2 ? (unsigned char)((r % 8) ? 0xff : r >> 8)
                 : (unsigned char)((r % 3) ? 0 : (r >> 8) % 4);
        }
        compare(c, clen, nx, nblock, bsize, "fuzz");
    }

    /* Long zero runs: an FS code, then many zero bytes, then a one. */
    for (bsize = 1; bsize <= 4; bsize *= 2) {
        int zeros;
        for (zeros = 0; zeros < 40; zeros++) {
            int k, clen = bsize + 1 + zeros + 3;
            memset(c, 0, clen);
            c[bsize] = 0x30; /* small FS, then zeros */
            c[bsize + 1 + zeros] = 0x80 >> (zeros % 8);
            for (k = 0; k < 3; k++) compare(c, clen - k, 4, 32, bsize, "zeros");
        }
    }

    printf("%ld cases, %ld failures\n", cases, failures);
    free(c);
    free(v);
    return failures ? 1 : 0;
}
