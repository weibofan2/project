#include <stdint.h>

enum { GEMM_BM = 4, GEMM_BK = 16, GEMM_BN = 16 };

typedef enum { GEMM_LINEAR, GEMM_QKV } GemmLayout;

typedef struct {
    GemmLayout layout;
    float *y;                 /* LINEAR: [m,n]. */
    float *q, *k, *v;         /* QKV: Q/K[heads,m,head_dim], V[m,heads*head_dim]. */
    unsigned heads, head_dim;
    float q_scale;
} GemmOutput;

void gemm_u8(unsigned m, unsigned n, unsigned k,
             const uint8_t *a, const uint8_t *w,
             uint8_t za, uint8_t zw, float sa, float sw,
             const float *bias, const GemmOutput *output);