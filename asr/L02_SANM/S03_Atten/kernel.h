enum { ATTN_HEADS = 4, ATTN_SEQ = 128, ATTN_DIM = 128, ATTN_WIDTH = 512 };

#ifndef ATTN_BM
#define ATTN_BM 4
#endif
#ifndef ATTN_BK
#define ATTN_BK 16
#endif
#ifndef ATTN_BN
#define ATTN_BN 16
#endif

void attention(const float q[ATTN_HEADS][ATTN_SEQ][ATTN_DIM],
                const float k[ATTN_HEADS][ATTN_SEQ][ATTN_DIM],
                const float v[ATTN_SEQ][ATTN_WIDTH], unsigned mask_start,
                float context[ATTN_SEQ][ATTN_WIDTH]);