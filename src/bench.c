#include <math.h>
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
void ffpmsg(const char *m) { (void)m; }
static uint64_t rng = 88172645463325252ULL;
static double unif(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (rng >> 11) * (1.0 / 9007199254740992.0); }
static double gauss(void) { double u = unif() + 1e-300, v = unif(); return sqrt(-2 * log(u)) * cos(6.283185307179586 * v); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
/* Decode one 100x100 tile (10000 px) repeatedly, like a tiled image. */
#define NX 10000
int main(void)
{
    static const double sigmas[] = {0, 1, 3, 10, 30, 100, 1000, 30000};
    unsigned char *c = malloc(1 << 20), *out = malloc(NX * 4);
    int *v = malloc(NX * sizeof(int));
    short *s = malloc(NX * sizeof(short));
    signed char *b = malloc(NX);
    int bsize, si, k, n, rep, reps;
    printf("%-6s %8s %8s %10s %10s %7s\n", "type", "sigma", "bits/px", "ref MB/s", "new MB/s", "speedup");
    for (bsize = 1; bsize <= 4; bsize *= 2)
        for (si = 0; si < 8; si++) {
            double sig = sigmas[si], best[2] = {1e9, 1e9};
            long lim = bsize == 1 ? 127 : bsize == 2 ? 32767 : 2147483647L;
            if (bsize == 1 && sig > 100) continue;
            if (bsize == 2 && sig > 10000) continue;
            for (k = 0; k < NX; k++) {
                double x = (bsize == 1 ? 0 : bsize == 2 ? 1000 : 100000) + sig * gauss();
                long y = lrint(x);
                if (y > lim) y = lim;
                if (y < -lim - 1) y = -lim - 1;
                v[k] = (int)y; s[k] = (short)y; b[k] = (signed char)y;
            }
            n = bsize == 4 ? fits_rcomp(v, NX, c, 1 << 20, 32) : bsize == 2 ? fits_rcomp_short(s, NX, c, 1 << 20, 32) : fits_rcomp_byte(b, NX, c, 1 << 20, 32);
            reps = 200;
            for (rep = 0; rep < 7; rep++) {
                int which;
                for (which = 0; which < 2; which++) {
                    double t0 = now(), t;
                    int r;
                    for (r = 0; r < reps; r++) {
                        if (which == 0) {
                            if (bsize == 4) ref_rdecomp(c, n, (unsigned int *)out, NX, 32);
                            else if (bsize == 2) ref_rdecomp_short(c, n, (unsigned short *)out, NX, 32);
                            else ref_rdecomp_byte(c, n, out, NX, 32);
                        } else {
                            if (bsize == 4) fits_rdecomp(c, n, (unsigned int *)out, NX, 32);
                            else if (bsize == 2) fits_rdecomp_short(c, n, (unsigned short *)out, NX, 32);
                            else fits_rdecomp_byte(c, n, out, NX, 32);
                        }
                    }
                    t = (now() - t0) / reps;
                    if (t < best[which]) best[which] = t;
                }
            }
            printf("int%-3d %8.0f %8.2f %10.0f %10.0f %6.2fx\n", bsize * 8, sig, 8.0 * n / NX,
                   NX * bsize / best[0] / 1e6, NX * bsize / best[1] / 1e6, best[0] / best[1]);
        }
    return 0;
}
