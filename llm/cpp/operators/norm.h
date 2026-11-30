using fp16 = _Float16;

// x、y 为连续存储的 [m, dim] FP16 数组，gamma、beta 为长度 dim 的 FP32 数组。
// epsilon、中间计算和累加使用 FP32，写入 y 时转换为 FP16。
// norm_type = 0：LayerNorm，y = (x - mean) / sqrt(var + epsilon) * gamma + beta。
// norm_type = 1：RMSNorm，  y = x / sqrt(mean(x*x) + epsilon) * gamma。

// 0：LayerNorm，使用 gamma 和 beta
//norm(m, dim, epsilon, x, gamma, beta, y, 0);

// 1：RMSNorm，只使用 gamma，beta 可传 nullptr
//norm(m, dim, epsilon, x, gamma, nullptr, y, 1);
void norm(unsigned m, unsigned dim, float epsilon,
          const fp16* x, const float* gamma, const float* beta,
          fp16* y, int norm_type);
