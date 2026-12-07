.PHONY: all build test test-repl bench compare clean repl install asan

all: build

build:
	./scripts/build.sh

test: build
	./scripts/test.sh

asan:
	./scripts/asan.sh

bench: build
	./scripts/bench.sh

compare: build
	./scripts/compare.sh

repl: build
	./scripts/repl.sh

test-repl: build
	./scripts/repl-startup.sh

clean:
	rm -rf build build-asan
