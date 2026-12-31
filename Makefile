.PHONY: help setup dev test test-all check lint lint-fix typecheck docs-install docs-build clean

help: ## Show available just recipes
	@just --list

setup: ## Provision the managed Python/test environment and JS workspace
	just setup
	just js-install

dev: setup ## Provision the managed dev environment
	@echo "Hermes Agent dev environment ready. Run 'make test ARGS=\"tests/agent/\"' to verify."

test: ## Run tests (pass ARGS="tests/agent/ -v"; defaults to the full suite)
	@if [ -n "$(ARGS)" ]; then just test $(ARGS); else just test-all; fi

test-all: ## Run the full Python test suite
	just test-all

check: ## Run every blocking lint/typecheck check CI runs
	just check

lint: check ## Alias for check

lint-fix: ## Apply repo autofixes (pinned ruff + JS workspaces)
	just fix

typecheck: ## Typecheck through the repo check harness
	just check

docs-install: ## Install the docs app's npm dependencies
	just docs-install

docs-build: ## Build the docs app
	just docs-build

clean: ## Remove local cache artifacts
	rm -rf .pytest_cache .ruff_cache
