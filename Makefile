CARGO ?= cargo
CARGO_TARGET_DIR ?= target
NPM ?= npm

.PHONY: all fmt fmt-check clippy test check build release clean doctor \
        web-install web-lint web-test web-build check-all

all: check

fmt:
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) $(CARGO) fmt --all

fmt-check:
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) $(CARGO) fmt --all --check

clippy:
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) $(CARGO) clippy --workspace --all-targets -- -D warnings

test:
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) $(CARGO) test --workspace --locked

check: fmt-check clippy test

web-install:
	cd web && $(NPM) ci

web-lint:
	cd web && $(NPM) run lint && $(NPM) run typecheck

web-test:
	cd web && $(NPM) run test

web-build:
	cd web && $(NPM) run build

check-all: check web-lint web-test web-build

build:
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) $(CARGO) build --workspace

release:
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) $(CARGO) build --release --locked --bin hermes

doctor:
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) $(CARGO) run --bin hermes -- doctor

clean:
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) $(CARGO) clean
