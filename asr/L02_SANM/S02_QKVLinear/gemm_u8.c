#include "gemm_u8.h"

void gemm_u8(unsigned m, unsigned n, unsigned k,
             const uint8_t *a, const uint8_t *w,
             uint8_t za, uint8_t zw, float sa, float sw,
             const float *bias, const GemmOutput *output)
{
    float multiplier = sa * sw;
    unsigned width = output->heads * output->head_dim;//512

    for (unsigned mb = 0; mb < m; mb += GEMM_BM) {
        for (unsigned nb = 0; nb < n; nb += GEMM_BN) { //tile BM*BN 4*16
            int32_t acc[GEMM_BM][GEMM_BN] = {{0}};

            for (unsigned kb = 0; kb < k; kb += GEMM_BK) {//tile BK=16
                for (unsigned mi = 0; mi < GEMM_BM && mb + mi < m; ++mi) {
                    for (unsigned ni = 0; ni < GEMM_BN && nb + ni < n; ++ni) {
                        for (unsigned ki = 0; ki < GEMM_BK && kb + ki < k; ++ki) {
                            unsigned p = kb + ki;
                            int32_t av = (int32_t)a[(mb + mi) * k + p] - (int32_t)za;//Aq[mb + mi][p]
                            int32_t wv = (int32_t)w[(nb + ni) * k + p] - (int32_t)zw;//Wq[nb + ni][p]
                            acc[mi][ni] += av * wv;
                        }
                    }
                }
            }

            //结果累加完，遍历tile
            for (unsigned mi = 0; mi < GEMM_BM && mb + mi < m; ++mi) {
                for (unsigned ni = 0; ni < GEMM_BN && nb + ni < n; ++ni) {
                    unsigned i = mb + mi;
                    unsigned j = nb + ni;
                    float restored = (float)acc[mi][ni] * multiplier;//*scale
                    float value = restored + bias[j];
                    //
                    if (output->layout == GEMM_LINEAR) {//连续写出 输出投影，FFN,CTC
                        output->y[i * n + j] = value;
                    } else {//QKV模式
                        unsigned c = j % width;//j=0～511  → Q段，j=512～1023 → K段，j=1024～1535 → V段
                        unsigned head = c / output->head_dim;
                        unsigned d = c % output->head_dim;
                        unsigned address = (head * m + i) * output->head_dim + d;//Q[head][位置][头内通道]
                        if (j < width)
                            output->q[address] = value * output->q_scale;
                        else if (j < 2 * width)
                            output->k[address] = value;
                        else
                            output->v[i * width + c] = value;
                    }
                }
            }
        }
    }
}
