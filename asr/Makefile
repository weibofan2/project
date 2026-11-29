CC ?= cc
AR ?= ar
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Werror -pedantic
LDLIBS ?= -lm

DEMO_SOURCES = demo.c sanm_layer.c \
	L01_InputPrepare/kernel.c \
	L02_SANM/module_samn.c \
	L02_SANM/S01_Layernorm/kernel.c \
	L02_SANM/S02_QKVLinear/kernel.c \
	L02_SANM/S02_QKVLinear/quantize_u8.c \
	L02_SANM/S02_QKVLinear/gemm_u8.c \
	L02_SANM/S03_Atten/kernel.c \
	L02_SANM/S03_Atten/linear_out/kernel.c \
	L02_SANM/S04_FSMN/kernel.c \
	L02_SANM/S05_FFN/ffn_up.c \
	L02_SANM/S05_FFN/ffn_down.c

DEMO_HEADERS = demo.h sanm_layer.h L01_InputPrepare/kernel.h \
	L02_SANM/module_samn.h L02_SANM/S01_Layernorm/kernel.h \
	L02_SANM/S02_QKVLinear/kernel.h L02_SANM/S02_QKVLinear/quantize_u8.h \
	L02_SANM/S02_QKVLinear/gemm_u8.h L02_SANM/S03_Atten/kernel.h \
	L02_SANM/S03_Atten/linear_out/kernel.h L02_SANM/S04_FSMN/kernel.h \
	L02_SANM/S05_FFN/ffn_up.h L02_SANM/S05_FFN/ffn_down.h

demo: $(DEMO_SOURCES) $(DEMO_HEADERS)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DSAMN_MODULE_NO_MAIN -DSANM_LAYER_NO_MAIN \
		$(DEMO_SOURCES) $(LDFLAGS) -o $@ $(LDLIBS)

ASR_SOURCES = $(DEMO_SOURCES) asr.c process.c CTC/decode.c
ASR_HEADERS = $(DEMO_HEADERS) asr.h process.h CTC/decode.h
ASR_OBJECTS = $(ASR_SOURCES:%.c=.build/%.o)
ASR_DEFINES = -DSAMN_MODULE_NO_MAIN -DSANM_LAYER_NO_MAIN \
	-DASR_DEMO_NO_MAIN -DASR_PROCESS_NO_MAIN -DASR_CTC_NO_MAIN

libasr.a: $(ASR_OBJECTS)
	$(AR) rcs $@ $^

.build/%.o: %.c $(ASR_HEADERS)
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(ASR_DEFINES) -c $< -o $@

process: process.c process.h
	$(CC) $(CPPFLAGS) $(CFLAGS) process.c $(LDFLAGS) -o $@ $(LDLIBS)

CTC/decode: CTC/decode.c CTC/decode.h
	$(CC) $(CPPFLAGS) $(CFLAGS) CTC/decode.c $(LDFLAGS) -o $@
