// 仅负责语言间调用的连接层；数值算子不包含本文件。
#include <exception>
#include <cmath>
#include <omp.h>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#define AS_API extern "C" __declspec(dllexport)
#else
#define AS_API extern "C" __attribute__((visibility("default")))
#endif
#include "../operators/add.h"
#include "../operators/attention_v.h"
#include "../operators/conv1d.h"
#include "../operators/conv_linear.h"
#include "../operators/embedding.h"
#include "../operators/gelu.h"
#include "../operators/kv_cache.h"
#include "../operators/merge_heads.h"
#include "../operators/multiply.h"
#include "../operators/norm.h"
#include "../operators/l2norm.h"
static_assert(sizeof(fp16) == 2, "Shared norm requires IEEE binary16 storage");
#include "../operators/qk_matmul.h"
#include "../operators/relu.h"
#include "../operators/rope.h"
#include "../operators/scale_mask.h"
#include "../operators/silu.h"
#include "../operators/softmax.h"
#include "../operators/split_heads.h"

namespace
{
thread_local std::string last_error;
}
#define CALL_KERNEL(body)                                                                          \
    try                                                                                            \
    {                                                                                              \
        body;                                                                                      \
        last_error.clear();                                                                        \
        return 0;                                                                                  \
    }                                                                                              \
    catch (const std::exception &e)                                                                \
    {                                                                                              \
        last_error = e.what();                                                                     \
        return -1;                                                                                 \
    }                                                                                              \
    catch (...)                                                                                    \
    {                                                                                              \
        last_error = "Unknown native error";                                                       \
        return -1;                                                                                 \
    }
AS_API const char *as_error() { return last_error.c_str(); }
AS_API int as_abi() { return 5; }
AS_API int as_threads(int N)
{
    CALL_KERNEL(if (N < 1 || N > 64) throw std::invalid_argument("threads must be 1..64");
                omp_set_num_threads(N))
}
AS_API int as_norm(unsigned R,unsigned D,float epsilon,const fp16* x,
                    const float* gamma,const float* beta,fp16* y,int norm_type)
{
    CALL_KERNEL(
        if(!x||!y||!gamma||!R||!D||R>0xffffffffu/D||!std::isfinite(epsilon)||epsilon<=0||
           (norm_type!=0&&norm_type!=1)||(norm_type==0&&!beta))
            throw std::invalid_argument("Invalid shared FP16 norm arguments");
        norm(R,D,epsilon,x,gamma,beta,y,norm_type))
}
AS_API int as_l2norm(unsigned R,unsigned D,float epsilon,const float* x,
                      const float* gamma,const float* beta,float* y)
{
    CALL_KERNEL(l2norm(R,D,epsilon,x,gamma,beta,y))
}
AS_API
    int as_conv_linear(unsigned B, unsigned C, unsigned H, unsigned W, unsigned O, unsigned KH,
                       unsigned KW, unsigned SH, unsigned SW, unsigned PH, unsigned PW, unsigned DH,
                       unsigned DW, unsigned G, const float *x, const float *weight,
                       const float *bias, float *y,
                       int mode){CALL_KERNEL(conv_linear(B, C, H, W, O, KH, KW, SH, SW, PH, PW, DH,
                                                         DW, G, x, weight, bias, y, mode))} AS_API
    int as_conv1d(unsigned B, unsigned C, unsigned T, unsigned O, unsigned K, unsigned stride,
                  unsigned padding, unsigned dilation, unsigned groups, const float *x,
                  const float *weight, const float *bias,
                  float *y){CALL_KERNEL(conv1d(B, C, T, O, K, stride, padding, dilation, groups, x,
                                               weight, bias, y))} AS_API
    int as_qk(unsigned B, unsigned HQ, unsigned HK, unsigned T, unsigned S, unsigned D,
              const float *q, const float *k,
              float *y){CALL_KERNEL(qk_matmul(B, HQ, HK, T, S, D, q, k, y))} AS_API
    int as_attention_v(unsigned B, unsigned HQ, unsigned HK, unsigned T, unsigned S, unsigned D,
                       const float *probability, const float *value, float *y){
        CALL_KERNEL(attention_v(B, HQ, HK, T, S, D, probability, value, y))} AS_API
    int as_scale_mask(unsigned B, unsigned H, unsigned T, unsigned S, float scale, int past,
                      const float *x,
                      float *y){CALL_KERNEL(scale_mask(B, H, T, S, scale, past, x, y))} AS_API
    int as_softmax(unsigned R, unsigned S, const float *x,
                   float *y){CALL_KERNEL(softmax(R, S, x, y))} AS_API
    int as_rope(unsigned B, unsigned H, unsigned T, unsigned D, const float *x, const float *cosine,
                const float *sine, float *x_cosine, float *rotated_sine){
        CALL_KERNEL(rope(B, H, T, D, x, cosine, sine, x_cosine, rotated_sine))} AS_API
    int as_embedding(unsigned R, unsigned V, unsigned C, const int64_t *ids, const float *weight,
                     float *y){CALL_KERNEL(embedding(R, V, C, ids, weight, y))} AS_API
    int as_kv_cache(unsigned B, unsigned H, unsigned P, unsigned T, unsigned D, const float *past_k,
                    const float *past_v, const float *k, const float *v, float *out_k,
                    float *out_v){
        CALL_KERNEL(kv_cache(B, H, P, T, D, past_k, past_v, k, v, out_k, out_v))} AS_API
    int as_split_heads(unsigned B, unsigned T, unsigned H, unsigned D, const float *x,
                       float *y){CALL_KERNEL(split_heads(B, T, H, D, x, y))} AS_API
    int as_merge_heads(unsigned B, unsigned H, unsigned T, unsigned D, const float *x,
                       float *y){CALL_KERNEL(merge_heads(B, H, T, D, x, y))}

AS_API int as_elementwise(size_t N, const float *x, const float *other, float *y, int mode)
{
    CALL_KERNEL(if (mode < 0 || mode > 4) throw std::invalid_argument("Invalid elementwise mode");
                if (mode == 0) silu(N, x, y); if (mode == 1) gelu(N, x, y);
                if (mode == 2) relu(N, x, y); if (mode == 3) add(N, x, other, y);
                if (mode == 4) multiply(N, x, other, y))
}
void linear_naive(unsigned R, unsigned C, unsigned O, const float *x, const float *w, float *y);
AS_API int as_linear_naive(unsigned R, unsigned C, unsigned O, const float *x, const float *weight,
                           float *y)
{
    CALL_KERNEL(linear_naive(R, C, O, x, weight, y))
}
