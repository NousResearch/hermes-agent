PLUGIN_ID := com.hermes-agent.slash-bridge
PLUGIN_VERSION := $(shell cat plugin.json | python3 -c "import sys,json; print(json.load(sys.stdin)['version'])")
BUNDLE_NAME := $(PLUGIN_ID)-$(PLUGIN_VERSION).tar.gz

GO ?= go
GOFLAGS ?=

DIST_DIR := dist
BIN_DIR := $(DIST_DIR)/server/dist

PLATFORMS := linux-amd64 linux-arm64 darwin-amd64 darwin-arm64

.PHONY: all build package clean test tidy

all: package

## Build binaries for all platforms.
build:
	@echo "Building server plugin..."
	@mkdir -p $(BIN_DIR)
	@for platform in $(PLATFORMS); do \
		os=$$(echo $$platform | cut -d- -f1); \
		arch=$$(echo $$platform | cut -d- -f2); \
		echo "  Building $$platform..."; \
		GOOS=$$os GOARCH=$$arch CGO_ENABLED=0 \
			$(GO) build $(GOFLAGS) -trimpath -o $(BIN_DIR)/plugin-$$platform . ; \
	done

## Package the plugin into a distributable tar.gz.
package: build
	@echo "Packaging plugin..."
	@cp plugin.json $(DIST_DIR)/
	@cd $(DIST_DIR) && tar -czf ../$(DIST_DIR)/$(BUNDLE_NAME) server/ plugin.json
	@rm -rf $(BIN_DIR) $(DIST_DIR)/plugin.json
	@echo "Plugin bundle: $(DIST_DIR)/$(BUNDLE_NAME)"

## Clean build artifacts.
clean:
	@rm -rf $(DIST_DIR)

## Run tests.
test:
	$(GO) test ./...

## Tidy dependencies.
tidy:
	$(GO) mod tidy