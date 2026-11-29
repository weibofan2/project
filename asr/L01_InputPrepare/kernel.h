#define K1_FRAMES 124
#define K1_DIM 560
#define K1_TASKS 4
#define K1_SEQ 128

void k1(float x[K1_FRAMES][K1_DIM], unsigned frames,float task[K1_TASKS][K1_DIM], float position[K1_SEQ][K1_DIM],float u[K1_SEQ][K1_DIM], char mask[K1_SEQ]);