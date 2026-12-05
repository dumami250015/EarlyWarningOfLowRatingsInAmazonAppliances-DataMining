#!/usr/bin/env sh
set -eu

project_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
project_python=${PROJECT_PYTHON:-"$project_dir/.venv/bin/python"}
if [ ! -x "$project_python" ]; then
    printf '%s\n' 'Create the project environment as described in code/README.md.' >&2
    exit 2
fi
exec "$project_python" "$project_dir/main.py" "$@"
