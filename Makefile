.PHONY: ask setup corpus questions grid report test lint check smoke
setup:
	uv sync
corpus:
	uv run python scripts/fetch_corpus.py
grid:
	uv run python scripts/run_grid.py
report:
	uv run python scripts/build_report.py
test:
	uv run pytest -q
lint:
	uv run ruff check .
check: lint test
	uv run python scripts/build_report.py --check
	uv run python scripts/publish_check.py
ask:
	uv run python -m docsragbench "$(Q)"
