#define _GNU_SOURCE
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#else
#error "cpu_power_stress supports only x86-64 and AArch64"
#endif
#include <omp.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    const double start = atof(argv[1]);
    const double end = start + atof(argv[2]);
    const int threads = (int)sysconf(_SC_NPROCESSORS_ONLN);
    /* Let GPU submission threads preempt CPU workers without leaving cores idle. */
    setpriority(PRIO_PROCESS, 0, 10);
    omp_set_num_threads(threads);
    /* Avoid interfering with CUDA initialization before the synchronized start. */
    while (now_sec() < start - 0.5) {
        struct timespec nap = {0, 10000000};
        nanosleep(&nap, NULL);
    }

#pragma omp parallel
    {
        int id = omp_get_thread_num();
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(id, &set);
        sched_setaffinity(0, sizeof(set), &set);
        while (now_sec() < start) sched_yield();

#if defined(__x86_64__) || defined(_M_X64)
        __m512d a0 = _mm512_set1_pd(0.11 + id * 1e-6);
        __m512d a1 = _mm512_set1_pd(0.22), a2 = _mm512_set1_pd(0.33);
        __m512d a3 = _mm512_set1_pd(0.44), a4 = _mm512_set1_pd(0.55);
        __m512d a5 = _mm512_set1_pd(0.66), a6 = _mm512_set1_pd(0.77);
        __m512d a7 = _mm512_set1_pd(0.88);
        /* a*x+y converges to 1.0 and remains finite during long runs. */
        const __m512d x = _mm512_set1_pd(0.999999);
        const __m512d y = _mm512_set1_pd(0.000001);
        while (now_sec() < end) {
            for (int i = 0; i < 100000; ++i) {
                a0 = _mm512_fmadd_pd(a0, x, y); a1 = _mm512_fmadd_pd(a1, x, y);
                a2 = _mm512_fmadd_pd(a2, x, y); a3 = _mm512_fmadd_pd(a3, x, y);
                a4 = _mm512_fmadd_pd(a4, x, y); a5 = _mm512_fmadd_pd(a5, x, y);
                a6 = _mm512_fmadd_pd(a6, x, y); a7 = _mm512_fmadd_pd(a7, x, y);
            }
            /* Prevent the compiler from removing the FMA loop. */
            __asm__ volatile ("" : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3),
                                  "+v"(a4), "+v"(a5), "+v"(a6), "+v"(a7));
        }
        /* Keep every accumulator observable to prevent dead-code elimination. */
        __m512d sum01 = _mm512_add_pd(a0, a1);
        __m512d sum23 = _mm512_add_pd(a2, a3);
        __m512d sum45 = _mm512_add_pd(a4, a5);
        __m512d sum67 = _mm512_add_pd(a6, a7);
        __m512d sum = _mm512_add_pd(_mm512_add_pd(sum01, sum23),
                                    _mm512_add_pd(sum45, sum67));
        volatile double sink = _mm512_reduce_add_pd(sum);
        (void)sink;
#elif defined(__aarch64__)
        float64x2_t a0 = vdupq_n_f64(0.11 + id * 1e-6);
        float64x2_t a1 = vdupq_n_f64(0.22), a2 = vdupq_n_f64(0.33);
        float64x2_t a3 = vdupq_n_f64(0.44), a4 = vdupq_n_f64(0.55);
        float64x2_t a5 = vdupq_n_f64(0.66), a6 = vdupq_n_f64(0.77);
        float64x2_t a7 = vdupq_n_f64(0.88);
        const float64x2_t x = vdupq_n_f64(0.999999);
        const float64x2_t y = vdupq_n_f64(0.000001);
        while (now_sec() < end) {
            for (int i = 0; i < 400000; ++i) {
                a0 = vfmaq_f64(y, a0, x); a1 = vfmaq_f64(y, a1, x);
                a2 = vfmaq_f64(y, a2, x); a3 = vfmaq_f64(y, a3, x);
                a4 = vfmaq_f64(y, a4, x); a5 = vfmaq_f64(y, a5, x);
                a6 = vfmaq_f64(y, a6, x); a7 = vfmaq_f64(y, a7, x);
            }
            __asm__ volatile ("" : "+w"(a0), "+w"(a1), "+w"(a2), "+w"(a3),
                                  "+w"(a4), "+w"(a5), "+w"(a6), "+w"(a7));
        }
        float64x2_t sum01 = vaddq_f64(a0, a1);
        float64x2_t sum23 = vaddq_f64(a2, a3);
        float64x2_t sum45 = vaddq_f64(a4, a5);
        float64x2_t sum67 = vaddq_f64(a6, a7);
        float64x2_t sum = vaddq_f64(vaddq_f64(sum01, sum23),
                                    vaddq_f64(sum45, sum67));
        volatile double sink = vaddvq_f64(sum);
        (void)sink;
#endif
    }
    return 0;
}
