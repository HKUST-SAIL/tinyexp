EXTRAS ?= pytorch

.PHONY: install
install: ## Install core dependencies while preserving machine-selected optional packages
	@echo "🚀 Creating virtual environment using uv"
	@uv sync --locked --inexact
	@uv run pre-commit install

.PHONY: install-pytorch
install-pytorch: install-without-pytorch ## Install PyTorch for this machine (EXTRAS=vit for tests, EXTRAS=vit,video for video tests)
	@uv pip install --python "$${UV_PROJECT_ENVIRONMENT:-.venv}" --torch-backend auto -e '.[$(EXTRAS)]'

.PHONY: install-without-pytorch
install-without-pytorch: ## Install core dependencies while preserving machine-selected accelerator packages
	@uv sync --locked --no-extra pytorch --inexact

.PHONY: generate-pyrightconfig
generate-pyrightconfig: ## Generate pyrightconfig.json from .venv Python
	@uv run python scripts/generate_pyrightconfig.py

.PHONY: check
check: ## Run code quality tools.
	@echo "🚀 Checking lock file consistency with 'pyproject.toml'"
	@uv lock --locked
	@echo "🚀 Linting code: Running pre-commit"
	@uv run pre-commit run -a
	# @echo "🚀 Static type checking: Running mypy"
	# @uv run mypy

test_shards := test-fast-help test-fast-ray test-fast-rest
test_help_file := tests/examples/test_examples_help_smoke.py
test_ray_files := tests/test_ray_multinode_integration.py tests/tiny_engine/test_ddp_accelerator.py
test_ray_redis := tests/utils/test_redis_utils.py::test_redis_cluster_manager_with_real_redis_on_ray

test_coverage_args := --no-cov
ifneq ($(test_coverage_dir),)
test_coverage_env = COVERAGE_FILE="$(test_coverage_dir)/.coverage.$@"
test_coverage_args := --cov --cov-config=pyproject.toml --cov-report=
endif
test_pytest = $(test_coverage_env) RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run python -m pytest -p no:cacheprovider $(test_coverage_args)

.PHONY: check-test-deps
check-test-deps:
	@uv run python -c 'from importlib.util import find_spec; \
		missing = [name for name in ("torch", "torchvision", "timm") if find_spec(name) is None]; \
		raise SystemExit("Missing test dependencies: " + ", ".join(missing) if missing else 0)' || { \
		printf '%s\n' \
			'For a fresh test environment: make install-pytorch EXTRAS=vit' \
			"With compatible PyTorch already installed: uv pip install --python \"$${UV_PROJECT_ENVIRONMENT:-.venv}\" -e '.[vit]'" >&2; \
		exit 1; \
	}

.PHONY: test-fast $(test_shards)
test-fast: check-test-deps ## Run the test suite in parallel without coverage (requires EXTRAS=vit)
	@$(MAKE) -j3 $(test_shards)

test-fast-help:
	@$(test_pytest) $(test_help_file)

# Keep the Ray integration tests in one pytest session so DDP and Redis share their fixture.
test-fast-ray:
	@$(test_pytest) $(test_ray_files) $(test_ray_redis)

test-fast-rest:
	@$(test_pytest) $(addprefix --ignore=,$(test_help_file) $(test_ray_files)) \
		--deselect=$(test_ray_redis)

.PHONY: test
test: check-test-deps ## Run the test suite in parallel and write coverage.xml (requires EXTRAS=vit)
	@coverage_dir=$$(mktemp -d) && \
		trap 'rm -rf "$$coverage_dir"' EXIT && \
		$(MAKE_COMMAND) -j3 $(test_shards) test_coverage_dir="$$coverage_dir" && \
		uv run coverage combine --rcfile=pyproject.toml $(foreach shard,$(test_shards),"$$coverage_dir/.coverage.$(shard)") && \
		uv run coverage xml --rcfile=pyproject.toml

.PHONY: build
build: clean-build ## Build wheel file
	@echo "🚀 Creating wheel file"
	@uvx --from build pyproject-build --installer uv

.PHONY: clean-build
clean-build: ## Clean build artifacts
	@echo "🚀 Removing build artifacts"
	@uv run python -c "import shutil; import os; shutil.rmtree('dist') if os.path.exists('dist') else None"

.PHONY: publish
publish: ## Publish a release to PyPI.
	@echo "🚀 Publishing."
	@uvx twine upload --repository pypi dist/*
	# @uvx twine upload --repository-url https://upload.pypi.org/legacy/ dist/*

.PHONY: build-and-publish
build-and-publish: build publish ## Build and publish.

.PHONY: release
release: ## Release with checks, tests, build, publish, commit, tag, and push. Usage: make release VERSION=0.0.4
	@if [ -z "$(VERSION)" ]; then echo "VERSION is required, e.g. make release VERSION=0.0.4"; exit 1; fi
	@./scripts/release.sh $(VERSION)

.PHONY: docs-test
docs-test: ## Test if documentation can be built without warnings or errors
	@uv run --locked --group docs zensical build --clean --strict

.PHONY: docs
docs: ## Build and serve the documentation
	@uv run --locked --group docs zensical serve

.PHONY: help
help:
	@uv run python -c "import re; \
	[[print(f'\033[36m{m[0]:<20}\033[0m {m[1]}') for m in re.findall(r'^([a-zA-Z_-]+):.*?## (.*)$$', open(makefile).read(), re.M)] for makefile in ('$(MAKEFILE_LIST)').strip().split()]"

.DEFAULT_GOAL := help
