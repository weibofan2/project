CC ?= cc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Werror -pedantic
LDLIBS ?= -lm
ASR_DIR ?= asr
PYTHON ?= python
ifeq ($(OS),Windows_NT)
EXEEXT := .exe
endif
TARGET := main$(EXEEXT)

.PHONY: all run run-asr test clean FORCE
all: $(TARGET)

$(TARGET): main.c llm/llm.c llm/llm.h $(ASR_DIR)/libasr.a $(ASR_DIR)/asr.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(ASR_DIR) main.c llm/llm.c \
		$(ASR_DIR)/libasr.a $(LDFLAGS) -o $@ $(LDLIBS)

ifneq ($(EXEEXT),)
.PHONY: main
main: $(TARGET)
endif

$(ASR_DIR)/libasr.a: FORCE
	$(MAKE) -C $(ASR_DIR) libasr.a

FORCE:

run: $(TARGET)
	cd "$(CURDIR)" && ./$(TARGET) $(ARGS)

run-asr: $(TARGET)
	cd "$(CURDIR)" && ./$(TARGET) --asr-only $(ARGS)

test:
	$(CC) $(CPPFLAGS) $(CFLAGS) -I. tests/test_llm_bridge.c llm/llm.c -o tests/llm_bridge_test$(EXEEXT)
	./tests/llm_bridge_test$(EXEEXT)
	$(PYTHON) -m unittest discover -s tests -p 'test_*.py' -v

clean:
	rm -f main main.exe tests/llm_bridge_test tests/llm_bridge_test.exe
