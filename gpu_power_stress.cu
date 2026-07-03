#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#define CUDA_OK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){fprintf(stderr,"GPU %d: %s\n",dev,cudaGetErrorString(e)); return;} } while(0)
#define BLAS_OK(x) do { cublasStatus_t e=(x); if(e!=CUBLAS_STATUS_SUCCESS){fprintf(stderr,"GPU %d: cuBLAS error %d\n",dev,(int)e); return;} } while(0)

static double now_sec() {
    using namespace std::chrono;
    return duration<double>(system_clock::now().time_since_epoch()).count();
}

__global__ static void fill_fp16(__half *p, size_t count, unsigned seed) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned x = (unsigned)i ^ seed;
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    p[i] = __float2half(0.5f + (float)(x & 0xffffU) / 65535.0f);
}

static void worker(int dev, double start, double duration) {
    CUDA_OK(cudaSetDevice(dev));
    /* 8192 x 8192 x 8192 FP16 Tensor Core matmul. */
    const int n = 8192;
    const long long stride = (long long)n * n;
    const int batch = 8;
    const size_t elements = (size_t)stride * batch;
    const size_t bytes = elements * sizeof(__half);
    __half *a=0, *b=0, *c=0;
    CUDA_OK(cudaMalloc(&a, bytes)); CUDA_OK(cudaMalloc(&b, bytes)); CUDA_OK(cudaMalloc(&c, bytes));
    const int threads = 256;
    const int blocks = (int)((elements + threads - 1) / threads);
    fill_fp16<<<blocks, threads>>>(a, elements, 0x12345678U + dev);
    fill_fp16<<<blocks, threads>>>(b, elements, 0x9abcdef0U + dev);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());
    cublasHandle_t h;
    BLAS_OK(cublasCreate(&h));
    BLAS_OK(cublasSetMathMode(h, CUBLAS_TENSOR_OP_MATH));
    const float alpha=1.0f, beta=0.0f;
    while (now_sec() < start) std::this_thread::yield();
    const double end = start + duration;
    while (now_sec() < end) {
        /* Submit asynchronously like torch.bmm; one stream preserves execution order. */
        for (int queued = 0; queued < 8; ++queued) {
            BLAS_OK(cublasGemmStridedBatchedEx(
                h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                &alpha,
                a, CUDA_R_16F, n, stride,
                b, CUDA_R_16F, n, stride,
                &beta,
                c, CUDA_R_16F, n, stride,
                batch, CUBLAS_COMPUTE_32F_FAST_16F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        /* Synchronize every eight submissions to bound the queue and check time. */
        CUDA_OK(cudaDeviceSynchronize());
    }
    cublasDestroy(h); cudaFree(a); cudaFree(b); cudaFree(c);
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    int count=0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 3;
    double start=atof(argv[1]), duration=atof(argv[2]);
    std::vector<std::thread> threads;
    for (int d=0; d<count; ++d) threads.emplace_back(worker, d, start, duration);
    for (auto &t: threads) t.join();
    return 0;
}
