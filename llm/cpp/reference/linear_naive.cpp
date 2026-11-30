#include <cstddef>
// 仅用于性能基准的FP32标量参考实现，R/C/O表示行数、输入特征和输出特征；缓冲区连续。
void linear_naive(unsigned R, unsigned C, unsigned O, const float *x, const float *w, float *y)
{
    for (unsigned r = 0; r < R; ++r)
        for (unsigned o = 0; o < O; ++o)
        {
            float sum = 0;
            for (unsigned c = 0; c < C; ++c)
                sum += x[size_t(r) * C + c] * w[size_t(o) * C + c];
            y[size_t(r) * O + o] = sum;
        }
}
