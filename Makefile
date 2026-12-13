
define d2-render
d2 $(1) docs/assets/$(basename $(notdir $(1))).$(2)
endef


.PHONY: all sync resync build test clean format lint fix typecheck check stubs \
		reset publish publish-test assets qa wheel release abi3audit wheel-test \
		coverage docs docs-serve docs-deploy \
		golden golden-audio soundfont test-audio instruments generated alda-diff shared-suite

all: sync

sync:
	@uv sync --reinstall-package aldakit

# Type stubs for the compiled extensions, from the built modules. Run after
# changing a binding; tests/test_stubs.py fails until the stubs match.
stubs:
	@for module in _libremidi _tsf; do \
		uv run python thirdparty/nanobind/src/stubgen.py -q \
			-m aldakit.$$module -o src/aldakit/$$module.pyi || exit 1; \
	done

resync: reset sync

build:
	@uv build

wheel:
	@uv build --wheel

VERSION := $(shell sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml)
ABI3_WHEEL = dist/aldakit-$(VERSION)-cp312-abi3-*.whl

# Only cp312-abi3 wheels are released: one wheel serves 3.12 and later.
release:
	@uv build --sdist
	@MACOSX_DEPLOYMENT_TARGET=11.0 uv build --wheel --python 3.12
	@$(MAKE) abi3audit wheel-test

# Check the wheels use only the stable ABI. CI runs the same check.
abi3audit:
	@uvx abi3audit --strict --report $(ABI3_WHEEL)

# Import the abi3 wheel on each supported interpreter, as CI does.
wheel-test:
	@for v in 3.12 3.13 3.14 3.15; do \
		echo "python $$v"; \
		uv run --isolated --no-project --python $$v \
			--with $$(ls $(ABI3_WHEEL)) \
			python -c "from aldakit import parse; print(parse('piano: c d e'))" || exit 1; \
	done

test:
	@uv run python -m pytest tests/ -v

coverage:
	@uv run python -m pytest --cov-report term-missing:skip-covered --cov=src/aldakit tests/

# Regenerate the committed instrument table from the language docs.
instruments:
	@uv run python scripts/gen_instruments.py

# Regenerate the golden MIDI fixtures. Review the diff: it shows exactly which
# notes changed, so an unintended change to how a score sounds is not silent.
golden:
	@uv run python scripts/gen_golden_midi.py

# Regenerate the golden audio fixtures. Renders every example with the pinned
# SoundFont, which takes about a minute; run 'make soundfont' first if it is
# not installed. Not part of 'generated', which must work without a download.
golden-audio:
	@uv run python scripts/gen_golden_audio.py

# Download the SoundFont the audio fixtures are pinned to.
soundfont:
	@uv run aldakit soundfont install TimGM6mb

# Run the tests that need audio, failing rather than skipping if the pinned
# SoundFont is missing. This is what CI runs.
test-audio:
	@ALDAKIT_REQUIRE_AUDIO_FIXTURES=1 uv run python -m pytest \
		tests/test_golden_audio.py tests/test_render.py -q

# Rewrite tests/shared_suite/*.expected from the committed Alda exports, so
# the suite other implementations copy records what Alda does.
shared-suite:
	@uv run python scripts/gen_shared_suite.py

generated: instruments golden shared-suite

# Compare output with the reference Alda exports in tests/alda_reference/.
# With alda and alda-player on PATH (or ALDA_DIR=dir), missing exports are made.
alda-diff:
	@uv run python scripts/alda_diff.py $(if $(ALDA_DIR),--alda $(ALDA_DIR))



format:
	@uv run ruff format src/ tests/

# Read-only, and the same command CI runs. 'make fix' is the one that edits.
lint:
	@uv run ruff check src/ tests/ scripts/

fix:
	@uv run ruff check --fix src/ tests/ scripts/

# CI type-checks on Linux, macOS and Windows, and the stdlib stubs differ
# between them: termios exists only on POSIX, msvcrt only on Windows. Each
# platform is checked here so a platform-specific error is caught locally
# rather than on the Windows runner. The uvx run checks with the latest ty.
typecheck:
	@for platform in linux darwin win32; do \
		echo "ty check --python-platform $$platform"; \
		uv run ty check --python-platform $$platform src/aldakit/ || exit 1; \
	done && uvx ty check src/

# What CI checks, in the order CI checks it. A target named for quality
# assurance that never ran the tests was the wrong shape.
qa: lint typecheck test

check:
	@uv run twine check dist/*

publish-test: check
	@uv run twine upload --verbose --repository testpypi dist/*

publish: check
	@uv run twine upload dist/*

docs:
	@uv run mkdocs build

docs-serve:
	@uv run mkdocs serve

docs-deploy:
	@uv run mkdocs gh-deploy --force

assets:
	@mkdir -p docs/assets
	@$(foreach f,$(wildcard docs/*.d2),$(call d2-render,$(f),svg);)
	@$(foreach f,$(wildcard docs/*.d2),$(call d2-render,$(f),pdf);)
	@$(foreach f,$(wildcard docs/*.d2),$(call d2-render,$(f),png);)

clean:
	@find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@# Per-version builds sort before .abi3.so and shadow it under PYTHONPATH=src.
	@rm -f src/aldakit/*.cpython-*.so src/aldakit/*.cpython-*.pyd

reset: clean
	@rm -rf build dist .venv
	@rm -rf .pytest_cache .ruff_cache
