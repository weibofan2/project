enum { FSMN_SEQ = 128, FSMN_DIM = 512, FSMN_TAPS = 11, FSMN_PAD = 5 };
void fsmn(const float v[FSMN_SEQ][FSMN_DIM],
           const float weight[FSMN_DIM][FSMN_TAPS], unsigned mask_start,
           float output[FSMN_SEQ][FSMN_DIM]);