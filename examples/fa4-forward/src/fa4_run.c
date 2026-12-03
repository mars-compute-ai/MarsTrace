// In-process entry for the FA4 forward kernel exported by CuTeDSL (export_to_c): the job's
// agent loads libfa4.so and calls fa4_run(batch, seqlen, heads, headdim, iters) in its own process.
// fa4_run() allocates Q, K, V, O in bf16 with layout (batch, seqlen, heads, headdim),
// fills Q/K/V with random values, then launches the kernel `iters` times.
#include <stdlib.h>
#include "fa4_fwd.h"

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)

// The four tensors share one layout; each header type has the same fields.
#define FILL(t, p) do { (t).data = (p); \
    (t).dynamic_shapes[0] = b; (t).dynamic_shapes[1] = s; (t).dynamic_shapes[2] = h; (t).dynamic_shapes[3] = d; \
    (t).dynamic_strides[0] = (int64_t)s * h * d; (t).dynamic_strides[1] = (int64_t)h * d; (t).dynamic_strides[2] = d; } while (0)


int fa4_run(int b, int s, int h, int d, int iters) {
    size_t n = (size_t)b * s * h * d, bytes = n * 2;
    uint16_t *host = malloc(bytes);
    void *q, *k, *v, *o;
    CHECK(cudaMalloc(&q, bytes)); CHECK(cudaMalloc(&k, bytes));
    CHECK(cudaMalloc(&v, bytes)); CHECK(cudaMalloc(&o, bytes));
    void *in[3] = {q, k, v};
    for (int t = 0; t < 3; t++) {
        // bf16 in [-1, 1): sign, exponent 126 or 127, random mantissa
        for (size_t i = 0; i < n; i++)
            host[i] = (uint16_t)((rand() & 0x8000) | (0x3F00 + (rand() & 0xFF)));
        CHECK(cudaMemcpy(in[t], host, bytes, cudaMemcpyHostToDevice));
    }
    free(host);

    fa4_fwd_Kernel_Module_t module;
    fa4_fwd_Kernel_Module_Load(&module);
    fa4_fwd_Tensor_m_q_t mq; fa4_fwd_Tensor_m_k_t mk; fa4_fwd_Tensor_m_v_t mv; fa4_fwd_Tensor_m_o_t mo;
    FILL(mq, q); FILL(mk, k); FILL(mv, v); FILL(mo, o);
    for (int i = 0; i < iters; i++) {
        int32_t ret = cute_dsl_fa4_fwd_wrapper(&module, &mq, &mk, &mv, &mo, 0);
        if (ret) { fprintf(stderr, "launch returned %d\n", ret); return 1; }
    }
    CHECK(cudaDeviceSynchronize());
    fa4_fwd_Kernel_Module_Unload(&module);
    cudaFree(q); cudaFree(k); cudaFree(v); cudaFree(o);
    return 0;
}
