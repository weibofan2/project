#include <stdint.h>
void quantize_u8(const float *x, unsigned count, uint8_t *aq,float *scale, uint8_t *zero_point);