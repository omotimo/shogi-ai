UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    CC ?= clang
    LIB_EXT := dylib
else
    CC ?= gcc
    LIB_EXT := so
endif

CFLAGS ?= -O3 -shared -fPIC -pthread
LDFLAGS ?= -lm

NATIVE_SRC := shogi_ai/native/shogi_core.c
NATIVE_HDR := shogi_ai/native/nnue_halfkp.h
NATIVE_LIB := shogi_ai/native/libshogi_core.$(LIB_EXT)

PYTHON ?= python3

.PHONY: build test bench sprt clean floodgate

build: $(NATIVE_LIB)

$(NATIVE_LIB): $(NATIVE_SRC) $(NATIVE_HDR)
	$(CC) $(CFLAGS) -o $(NATIVE_LIB).new $(NATIVE_SRC) $(LDFLAGS)
	mv $(NATIVE_LIB).new $(NATIVE_LIB)
	@ls -lh $(NATIVE_LIB)

test: build
	$(PYTHON) -m unittest discover -s tests -v

bench: build
	$(PYTHON) bench_rating.py --label "manual_bench" --eval fast --threads 4 --games 4 --movetime 80 --floodgate

sprt: build
	$(PYTHON) scripts/sprt_match.py --base classical --test fast --games 10 --movetime 100

floodgate: build
	$(PYTHON) -u run_floodgate.py --user sisaku1 --password "floodgate-300-10F,YOUR_SECRET_TRIP" --eval fast --threads 4 --tt-mb 64 --games 0 --delay-ms 1500 --verbose

clean:
	rm -f shogi_ai/native/*.dylib shogi_ai/native/*.dylib.new shogi_ai/native/*.so shogi_ai/native/*.o
