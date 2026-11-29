#ifndef LAYERNORM_KERNEL_H
#define LAYERNORM_KERNEL_H

/* C99 及以上：m、dim 调用时传值，均须大于 0。
 * x、y 为连续的 [m,dim] 数组，gamma、beta 长度为 dim。
 * epsilon 为方差稳定项，须大于 0。
 */
void layernorm(unsigned m, unsigned dim, float epsilon,
               float x[m][dim], const float gamma[dim],
               const float beta[dim], float y[m][dim]);

#endif
