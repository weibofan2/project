#include <math.h>
#include "kernel.h"

void attention(const float q[ATTN_HEADS][ATTN_SEQ][ATTN_DIM],
                const float k[ATTN_HEADS][ATTN_SEQ][ATTN_DIM],
                const float v[ATTN_SEQ][ATTN_WIDTH], unsigned mask_start,
                float context[ATTN_SEQ][ATTN_WIDTH])
{
    float qbuf[ATTN_BM][ATTN_DIM];
    float score[ATTN_BM][ATTN_SEQ];
    float acc[ATTN_BM][ATTN_BN];
    union {
        float k[ATTN_BN][ATTN_BK];
        float v[ATTN_BK][ATTN_BN];
    } tile;

    for (unsigned h = 0; h < ATTN_HEADS; ++h) {
        for (unsigned mb = 0; mb < ATTN_SEQ; mb += ATTN_BM) {
            //qbuf BM*K
            unsigned rows = ATTN_SEQ - mb;
            if (rows > ATTN_BM) rows = ATTN_BM;

            for (unsigned mi = 0; mi < rows; ++mi)
                for (unsigned d = 0; d < ATTN_DIM; ++d)
                    qbuf[mi][d] = q[h][mb + mi][d];

            //1.分块计算 Q × Kᵀ
            for (unsigned nb = 0; nb < ATTN_SEQ; nb += ATTN_BN) {//遍历所有k tile
                unsigned cols = ATTN_SEQ - nb;
                if (cols > ATTN_BN) cols = ATTN_BN;
                for (unsigned mi = 0; mi < rows; ++mi)//acc BM*BN
                    for (unsigned ni = 0; ni < cols; ++ni)
                        acc[mi][ni] = 0.0f;

                for (unsigned kb = 0; kb < ATTN_DIM; kb += ATTN_BK) {// K/BK次
                    unsigned depth = ATTN_DIM - kb;
                    if (depth > ATTN_BK) depth = ATTN_BK;
                    for (unsigned ni = 0; ni < cols; ++ni)
                        for (unsigned ki = 0; ki < depth; ++ki)
                            tile.k[ni][ki] = k[h][nb + ni][kb + ki];// K tile BN*BK

                    for (unsigned mi = 0; mi < rows; ++mi)
                        for (unsigned ni = 0; ni < cols; ++ni)
                            for (unsigned ki = 0; ki < depth; ++ki)
                                acc[mi][ni] += qbuf[mi][kb + ki] * tile.k[ni][ki];//BM*BK*BN -> BM*K*BN
                }

                for (unsigned mi = 0; mi < rows; ++mi)
                    for (unsigned ni = 0; ni < cols; ++ni)
                        score[mi][nb + ni] = nb + ni < mask_start
                                             ? acc[mi][ni] : -INFINITY;//mask
            }

            //2.score BM*N 每行统计，softmax
            for (unsigned mi = 0; mi < rows; ++mi) {
                float maximum = score[mi][0];
                for (unsigned j = 1; j < mask_start; ++j)
                    if (score[mi][j] > maximum) maximum = score[mi][j];

                float denominator = 0.0f;
                for (unsigned j = 0; j < mask_start; ++j) {
                    score[mi][j] = expf(score[mi][j] - maximum);
                    denominator += score[mi][j];
                }
                for (unsigned j = 0; j < ATTN_SEQ; ++j)
                    score[mi][j] = j < mask_start
                                    ? score[mi][j] / denominator : 0.0f;
            }

            //3.分块计算 P × V
            for (unsigned nb = 0; nb < ATTN_DIM; nb += ATTN_BN) {//遍历所有V tile
                unsigned cols = ATTN_DIM - nb;
                if (cols > ATTN_BN) cols = ATTN_BN;
                for (unsigned mi = 0; mi < rows; ++mi)
                    for (unsigned ni = 0; ni < cols; ++ni)
                        acc[mi][ni] = 0.0f;

                for (unsigned kb = 0; kb < ATTN_SEQ; kb += ATTN_BK) {
                    unsigned depth = ATTN_SEQ - kb;
                    if (depth > ATTN_BK) depth = ATTN_BK;
                    for (unsigned ki = 0; ki < depth; ++ki)
                        for (unsigned ni = 0; ni < cols; ++ni)
                            tile.v[ki][ni] = v[kb + ki][h * ATTN_DIM + nb + ni];//BN*BK

                    for (unsigned mi = 0; mi < rows; ++mi)
                        for (unsigned ni = 0; ni < cols; ++ni)
                            for (unsigned ki = 0; ki < depth; ++ki)
                                acc[mi][ni] += score[mi][kb + ki] * tile.v[ki][ni];
                }

                for (unsigned mi = 0; mi < rows; ++mi)
                    for (unsigned ni = 0; ni < cols; ++ni)
                        context[mb + mi][h * ATTN_DIM + nb + ni] = acc[mi][ni];//BM*BN -> BM*N
            }
        }
    }
}
