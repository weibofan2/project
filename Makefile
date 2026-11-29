CC ?= cc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Werror -pedantic
LDLIBS ?= -lm
ASR_DIR ?= asr

.PHONY: all run clean FORCE
all: main

main: main.c $(ASR_DIR)/libasr.a $(ASR_DIR)/asr.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(ASR_DIR) main.c \
		$(ASR_DIR)/libasr.a $(LDFLAGS) -o $@ $(LDLIBS)

$(ASR_DIR)/libasr.a: FORCE
	$(MAKE) -C $(ASR_DIR) libasr.a

FORCE:

run: main
	cd "$(CURDIR)" && ./main

clean:
	rm -f main
