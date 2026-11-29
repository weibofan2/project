#include <stdio.h>
#include "kernel.h"

void run_k1(float x[][K1_DIM], unsigned frames,
            float task[K1_TASKS][K1_DIM],float position[K1_SEQ][K1_DIM],
            float u[K1_SEQ][K1_DIM], char mask[K1_SEQ])
{
    float padded[K1_FRAMES][K1_DIM] = {0};

    for (unsigned t = 0; t < frames; ++t)
        for (unsigned c = 0; c < K1_DIM; ++c)
            padded[t][c] = x[t][c];

    k1(padded, frames, task, position, u, mask);
}

int main(){
    float x[83][K1_DIM];
    float task[K1_TASKS][K1_DIM];
    float position[K1_SEQ][K1_DIM];
    float u[K1_SEQ][K1_DIM];
    char mask[K1_SEQ];
    unsigned frames = 83;

    char *input_names[] = {
        "../fbank.bin", "embedding.bin", "position.bin"
    };

    void *input_data[] = {x, task, position};
    size_t input_sizes[] = {sizeof x, sizeof task, sizeof position};

    for(int i = 0;i < 3;++i){
        FILE *file = fopen(input_names[i], "rb");
        fread(input_data[i], 1, input_sizes[i], file);
        fclose(file);
    }
    run_k1(x,frames,task,position,u,mask);
    
    char *output_names[] = {"k1_output.bin", "mask.bin"};
    void *output_data[] = {u, mask};
    size_t output_sizes[] = {sizeof u, sizeof mask};

    for (int i = 0; i < 2; ++i) {
        FILE *file = fopen(output_names[i], "wb");
        fwrite(output_data[i], 1, output_sizes[i], file);
        fclose(file);
    }

    printf("fbank: float32[83,560] -> float32[124,560], zero padding=41 rows\n");
    printf("K1: output=[128,560], valid_rows=%u, padding_rows=%u\n",
           frames + K1_TASKS, K1_FRAMES - frames);
    printf("x[0][0]=%.9g, u[4][0]=%.9g\n", x[0][0], (double)u[4][0]);
    printf("mask[86]=%u, mask[87]=%u\n", (unsigned)mask[86], (unsigned)mask[87]);
    printf("saved k1_output.bin (%zu bytes), mask.bin (%zu bytes)\n",
           sizeof u, sizeof mask);
    return 0;
}