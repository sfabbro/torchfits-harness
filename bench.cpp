// pread+convert strategies for a big-endian float32 image in the page cache.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

static void bswap32(const void* s, void* d, size_t n) {
    const uint32_t* a = (const uint32_t*)s;
    uint32_t* b = (uint32_t*)d;
    for (size_t i = 0; i < n; ++i) b[i] = __builtin_bswap32(a[i]);
}
static bool pread_full(int fd, uint8_t* p, size_t n, off_t off) {
    while (n) {
        ssize_t g = pread(fd, p, n, off);
        if (g <= 0) return false;
        p += g; n -= g; off += g;
    }
    return true;
}
static double now() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void* alloc(size_t n) { void* p = nullptr; posix_memalign(&p, 64, n); return p; }

// Run fn on T threads over [0, nchunks) contiguous blocks (T=1 inline).
template <class F> static void par(int T, size_t nchunks, F fn) {
    if (T <= 1) { fn(0, nchunks); return; }
    std::vector<std::thread> th;
    size_t per = (nchunks + T - 1) / T;
    for (int t = 1; t < T; ++t) {
        size_t a = t * per, b = std::min(nchunks, a + per);
        if (a < b) th.emplace_back([=] { fn(a, b); });
    }
    fn(0, std::min(nchunks, per));
    for (auto& x : th) x.join();
}

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "img.bin";
    int iters = argc > 2 ? atoi(argv[2]) : 40;
    int ncpu = (int)std::thread::hardware_concurrency();
    size_t sizes[] = {1u << 20, 4u << 20, 16u << 20, 64u << 20};
    printf("cpus %d\n%-8s %-22s %9s %9s\n", ncpu, "MB", "variant", "median", "min");
    for (size_t nbytes : sizes) {
        {
            std::vector<uint8_t> buf(nbytes + 2880);
            for (size_t i = 0; i < buf.size(); ++i) buf[i] = (uint8_t)(i * 2654435761u >> 13);
            FILE* f = fopen(path, "wb"); fwrite(buf.data(), 1, buf.size(), f); fclose(f);
        }
        int fd = open(path, O_RDONLY);
        const off_t off = 2880;
        const size_t n = nbytes / 4;
        std::vector<uint32_t> ref(n);
        { uint8_t* t = (uint8_t*)alloc(nbytes); pread_full(fd, t, nbytes, off); bswap32(t, ref.data(), n); free(t); }
        struct V { const char* name; int kind; int T; size_t chunk; };
        std::vector<V> vs = {
            {"whole+convert", 0, 1, 0},
            {"chunk64K serial", 1, 1, 64 << 10},
            {"chunk256K serial", 1, 1, 256 << 10},
            {"chunk1M serial", 1, 1, 1 << 20},
            {"chunk256K T2", 1, 2, 256 << 10},
            {"chunk256K T4", 1, 4, 256 << 10},
            {"chunk256K T8", 1, std::min(8, ncpu), 256 << 10},
            {"whole T4 (no chunk)", 2, 4, 0},
            {"mmap+convert", 3, 1, 0},
        };
        for (auto& v : vs) {
            std::vector<double> ts;
            for (int it = 0; it < iters; ++it) {
                double t0 = now();
                uint8_t* dst = (uint8_t*)alloc(nbytes);  // fresh, like a new tensor
                bool ok = true;
                if (v.kind == 0) {
                    ok = pread_full(fd, dst, nbytes, off);
                    bswap32(dst, dst, n);
                } else if (v.kind == 1) {
                    size_t nch = (nbytes + v.chunk - 1) / v.chunk;
                    std::atomic<bool> good{true};
                    par(v.T, nch, [&](size_t a, size_t b) {
                        for (size_t c = a; c < b; ++c) {
                            size_t o = c * v.chunk, len = std::min(v.chunk, nbytes - o);
                            if (!pread_full(fd, dst + o, len, off + o)) good = false;
                            bswap32(dst + o, dst + o, len / 4);
                        }
                    });
                    ok = good;
                } else if (v.kind == 2) {
                    size_t blk = (nbytes / v.T + 4095) & ~size_t(4095);
                    size_t nch = (nbytes + blk - 1) / blk;
                    par(v.T, nch, [&](size_t a, size_t b) {
                        for (size_t c = a; c < b; ++c) {
                            size_t o = c * blk, len = std::min(blk, nbytes - o);
                            pread_full(fd, dst + o, len, off + o);
                            bswap32(dst + o, dst + o, len / 4);
                        }
                    });
                } else {
                    long pg = sysconf(_SC_PAGESIZE);
                    off_t po = off & ~(off_t)(pg - 1);
                    size_t ml = nbytes + (off - po);
                    void* m = mmap(nullptr, ml, PROT_READ, MAP_SHARED, fd, po);
                    bswap32((uint8_t*)m + (off - po), dst, n);
                    munmap(m, ml);
                }
                double t1 = now();
                if (!ok || memcmp(dst, ref.data(), nbytes) != 0) { printf("MISMATCH %s\n", v.name); return 1; }
                free(dst);
                ts.push_back(t1 - t0);
            }
            std::sort(ts.begin(), ts.end());
            printf("%-8zu %-22s %9.3f %9.3f\n", nbytes >> 20, v.name, ts[ts.size() / 2], ts[0]);
        }
        close(fd);
    }
    return 0;
}
