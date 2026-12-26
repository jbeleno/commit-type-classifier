#!/bin/sh
# Everything that must pass before publishing: ./check.sh
set -eu
cd "$(dirname "$0")"

for python in 3.12 3.14; do
    echo "== Python $python"
    uv run --locked --isolated --python "$python" sh -c '
        ruff check . && ruff format --check . && mypy &&
        pytest -q --cov --cov-fail-under=90
    '
done

echo "== Experiments, without the networks"
uv run --locked --isolated --with rich --with tabulate sh -c '
    cd experiments && ruff check . && pytest -q tests
'
echo "All good"
