UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    CC ?= clang
    LIB_EXT := dylib
    UNAME_M := $(shell uname -m)
    ifeq ($(UNAME_M),arm64)
        DOTPROD_OK := $(shell sysctl -n hw.optional.arm.FEAT_DotProd 2>/dev/null)
        ifeq ($(DOTPROD_OK),1)
            ARCH_FLAGS ?= -march=armv8.2-a+dotprod
        endif
    endif
else
    CC ?= gcc
    LIB_EXT := so
endif

CFLAGS ?= -O3 $(ARCH_FLAGS) -shared -fPIC -pthread
LDFLAGS ?= -lm

NATIVE_SRC := shogi_ai/native/shogi_core.c
NATIVE_HDR := shogi_ai/native/nnue_halfkp.h
NATIVE_LIB := shogi_ai/native/libshogi_core.$(LIB_EXT)

PYTHON ?= python3

.PHONY: build test safety bench ladder report dataset dataset-1m sisaku2-parse auto-nnue sprt clean floodgate

build: $(NATIVE_LIB)

$(NATIVE_LIB): $(NATIVE_SRC) $(NATIVE_HDR)
	$(CC) $(CFLAGS) -o $(NATIVE_LIB).new $(NATIVE_SRC) $(LDFLAGS)
	mv $(NATIVE_LIB).new $(NATIVE_LIB)
	@ls -lh $(NATIVE_LIB)

test: build
	$(PYTHON) -m unittest discover -s tests -v

safety:
	$(PYTHON) scripts/check_public_safety.py --all-tracked

bench: build
	$(PYTHON) bench_rating.py --label "manual_bench" --eval fast --threads 4 --games 4 --movetime 80 --floodgate

ladder: build
	$(PYTHON) scripts/benchmark_ladder.py --label "manual_ladder" --games-per-tier 2 --movetime 100 --threads 4

report:
	$(PYTHON) scripts/report_progress.py

dataset: build
	$(PYTHON) scripts/generate_dataset.py --from-csa games --selfplay-games 600 --workers 4 --nodes 5000 --random-plies 8 --max-moves 160 --out data/train_v2.jsonl

dataset-1m:
	$(PYTHON) -u scripts/generate_fs_dataset.py --target-samples 875000 --nodes 1000 --workers 4 --out-dir data/fs_1m

sisaku2-parse:
	$(PYTHON) -u scripts/parse_floodgate_kifu.py --in data/floodgate_raw --out-dir data/sisaku2_fg

auto-nnue: build
	$(PYTHON) -u scripts/auto_train_and_eval.py --data data/train_v2.jsonl --label "v6_halfkp_v2" --out weights/halfkp_v2.nnue --epochs 15 --sprt-games 12 --ladder-games 2 --movetime 100 --threads 4

sprt: build
	$(PYTHON) scripts/sprt_match.py --base classical --test fast --games 10 --movetime 100

CSA_USER ?= YOUR_USER
CSA_PASSWORD ?= floodgate-300-10F,YOUR_SECRET_TRIP

floodgate: build
	$(PYTHON) -u run_floodgate.py --user "$(CSA_USER)" --password "$(CSA_PASSWORD)" --eval fast --threads 4 --tt-mb 64 --games 0 --delay-ms 1500 --verbose

clean:
	rm -f shogi_ai/native/*.dylib shogi_ai/native/*.dylib.new shogi_ai/native/*.so shogi_ai/native/*.o
