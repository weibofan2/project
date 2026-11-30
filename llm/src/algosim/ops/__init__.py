"""模型调用的便利接口；每个数值算子均有独立的C++源码和头文件。"""
from ..native import set_threads
from .conv_linear import conv_linear_fp16_BTC_or_BCHW_to_BTO_or_BOHW, _conv_linear_fp16_BTC_or_BCHW_to_BTO_or_BOHW, linear_fp16_BTC_OC_to_BTO, conv2d_fp16_BCHW_OIHW_to_BOHW
from .normalization import norm_fp16_RD_to_RD, l2norm_fp32_RD_to_RD, NORM_LAYER, NORM_RMS, NORM_L2, normalization_fp16_RD_to_RD, rmsnorm_fp16_RD_to_RD, layernorm_fp16_RD_to_RD, l2norm_fp16_RD_to_RD
from .convolution import conv1d_fp16_BCT_OIK_to_BOT
from .softmax import softmax_fp16_RS_to_RS
from .elementwise import elementwise_fp16_N_to_N, silu_fp16_N_to_N, gelu_fp16_N_to_N, relu_fp16_N_to_N, add_fp16_N_N_to_N, multiply_fp16_N_N_to_N
from .rope import rope_fp16_BHTD_BTD_to_BHTD
from .embedding import embedding_i64_BT_fp16_VC_to_BTC
from .attention import attention_fp16_BHTD_BHSD_to_BHTD, qk_matmul_fp16_BHTD_BHSD_to_BHTS, scale_mask_fp16_BHTS_to_BHTS, attention_v_fp16_BHTS_BHSD_to_BHTD
from .layout import split_heads_fp16_BTC_to_BHTD, merge_heads_fp16_BHTD_to_BTC, kv_cache_fp16_BHPD_BHTD_to_BHSD

from .conv_linear import MODE_CONV2D, MODE_LINEAR
