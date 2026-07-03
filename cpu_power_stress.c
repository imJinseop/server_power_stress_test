#define _GNU_SOURCE
#include <immintrin.h>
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
    }
    return 0;
}
