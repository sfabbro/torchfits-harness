/* Time the primitives of one 64-wide float32 cutout of a 2048x2048 image
   (16 MiB, page-cached) on this host: row preads, a lazy map (no advice),
   the 1.3.3 eager map (MADV_RANDOM + MADV_WILLNEED), and their parts.
   Interleaved over rounds, order rotated; prints the median us per call
   and minor faults per call. */
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

enum { W = 2048, H = 2048, EB = 4, HDR = 2880, X1 = 1000, Y1 = 600, CW = 64 };
static int fd;
static size_t len;
static uint8_t out[CW * EB * 1400];

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
static long minflt(void) {
    struct rusage u;
    getrusage(RUSAGE_SELF, &u);
    return u.ru_minflt;
}
static off_t row_off(int r) { return HDR + ((off_t)(Y1 + r) * W + X1) * EB; }

static void op_pread(int rows) {
    for (int r = 0; r < rows; r++)
        if (pread(fd, out + r * CW * EB, CW * EB, row_off(r)) != CW * EB) abort();
}
static void op_map(int rows, int advice) {
    uint8_t* p = mmap(NULL, len, PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) abort();
    if (advice & 1) madvise(p, len, MADV_RANDOM);
    if (advice & 2) madvise(p, len, MADV_WILLNEED);
    for (int r = 0; r < rows; r++) memcpy(out + r * CW * EB, p + row_off(r), CW * EB);
    munmap(p, len);
}
static void op_open_close(int rows) { (void)rows; close(open("cutprobe.dat", O_RDONLY)); }

typedef struct { const char* name; int rows; int advice; int kind; } Op;
static void run(const Op* o) {
    if (o->kind == 0) op_pread(o->rows);
    else if (o->kind == 1) op_map(o->rows, o->advice);
    else op_open_close(0);
}

int main(int argc, char** argv) {
    int rounds = argc > 1 ? atoi(argv[1]) : 40;
    len = HDR + (size_t)W * H * EB;
    int wfd = open("cutprobe.dat", O_CREAT | O_TRUNC | O_WRONLY, 0644);
    uint8_t* buf = malloc(len);
    for (size_t i = 0; i < len; i++) buf[i] = (uint8_t)(i * 2654435761u >> 13);
    if (write(wfd, buf, len) != (ssize_t)len) abort();
    close(wfd);
    free(buf);
    fd = open("cutprobe.dat", O_RDONLY);
    Op ops[] = {
        {"open_close", 0, 0, 2},       {"map_unmap", 0, 0, 1},
        {"willneed_unmap", 0, 2, 1},   {"random_willneed_unmap", 0, 3, 1},
        {"pread_1", 1, 0, 0},          {"pread_16", 16, 0, 0},
        {"lazy_16", 16, 0, 1},         {"eager_16", 16, 3, 1},
        {"pread_64", 64, 0, 0},        {"lazy_64", 64, 0, 1},
        {"random_64", 64, 1, 1},       {"eager_64", 64, 3, 1},
        {"pread_256", 256, 0, 0},      {"lazy_256", 256, 0, 1},
        {"eager_256", 256, 3, 1},      {"pread_1024", 1024, 0, 0},
        {"lazy_1024", 1024, 0, 1},     {"eager_1024", 1024, 3, 1},
    };
    enum { N = sizeof ops / sizeof ops[0] };
    static double us[N][400];
    static double flt[N][400];
    for (int i = 0; i < N; i++) for (int k = 0; k < 20; k++) run(&ops[i]);
    for (int rnd = 0; rnd < rounds; rnd++) {
        for (int j = 0; j < N; j++) {
            int i = (j + rnd) % N;
            int batch = ops[i].rows >= 256 ? 10 : 50;
            long f0 = minflt();
            double t0 = now_us();
            for (int k = 0; k < batch; k++) run(&ops[i]);
            us[i][rnd] = (now_us() - t0) / batch;
            flt[i][rnd] = (double)(minflt() - f0) / batch;
        }
    }
    for (int i = 0; i < N; i++) {
        for (int a = 0; a < rounds; a++)
            for (int b = a + 1; b < rounds; b++) {
                if (us[i][b] < us[i][a]) { double t = us[i][a]; us[i][a] = us[i][b]; us[i][b] = t; }
                if (flt[i][b] < flt[i][a]) { double t = flt[i][a]; flt[i][a] = flt[i][b]; flt[i][b] = t; }
            }
        printf("%-24s %9.2f us  (p10 %8.2f p90 %8.2f)  minflt %6.1f\n", ops[i].name,
               us[i][rounds / 2], us[i][rounds / 10], us[i][rounds * 9 / 10], flt[i][rounds / 2]);
    }
    unlink("cutprobe.dat");
    return 0;
}
