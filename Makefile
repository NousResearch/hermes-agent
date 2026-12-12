CARGO ?= cargo
CARGO_TARGET_DIR ?= target

.PHONY: all fmt fmt-check clippy test check build release clean doctor

all: check

fmt:
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) $(CARGO) fmt --all

fmt-check:
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) $(CARGO) fmt --all --check

clippy:
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) $(CARGO) clippy --workspace --all-targets -- -D warnings

test:
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) $(CARGO) test --workspace

check: fmt-check clippy test

build:
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) $(CARGO) build --workspace

release:
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) $(CARGO) build --release --locked --bin hermes

doctor:
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) $(CARGO) run --bin hermes -- doctor

clean:
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) $(CARGO) clean
