#!/usr/bin/env bash
# One-command PyPI publish for contextsweep.
# Usage:
#   bash scripts/check_release.sh                        # build + twine + venv smoke (no upload)
#   PYPI_TOKEN=pypi-... bash scripts/publish.sh --test   # TestPyPI
#   PYPI_TOKEN=pypi-... bash scripts/publish.sh          # real PyPI
set -euo pipefail
cd "$(dirname "$0")/.."

VERSION="$(python3 -c "import tomllib; print(tomllib.load(open('pyproject.toml','rb'))['project']['version'])")"

if [ -z "${PYPI_TOKEN:-}" ]; then
  echo "ERROR: set PYPI_TOKEN (pypi.org -> Account settings -> API tokens)" >&2
  echo "       Or run: bash scripts/check_release.sh   # no upload" >&2
  exit 1
fi

if ! compgen -G "dist/contextsweep-${VERSION}-*.whl" > /dev/null; then
  bash scripts/check_release.sh
fi

TWINE_VENV="${TWINE_VENV:-/tmp/cs-twine-venv}"
if [ ! -x "$TWINE_VENV/bin/twine" ]; then
  python3 -m venv "$TWINE_VENV"
  "$TWINE_VENV/bin/pip" install -q --upgrade pip twine
fi

echo "== metadata check =="
"$TWINE_VENV/bin/twine" check "dist/contextsweep-${VERSION}"*

TWINE_ARGS=(--username __token__ --password "$PYPI_TOKEN")
if [ "${1:-}" = "--test" ]; then
  TWINE_ARGS+=(--repository testpypi)
  echo "== uploading ${VERSION} to TestPyPI =="
else
  echo "== uploading ${VERSION} to PyPI =="
fi

"$TWINE_VENV/bin/twine" upload "${TWINE_ARGS[@]}" \
  "dist/contextsweep-${VERSION}.tar.gz" \
  dist/contextsweep-"${VERSION}"-*.whl

cat <<EOF

== published ${VERSION}. verify in a clean venv: ==
python3 -m venv /tmp/cs-verify && /tmp/cs-verify/bin/pip install -U contextsweep
/tmp/cs-verify/bin/contextsweep --help
/tmp/cs-verify/bin/contextsweep-proxy --help
EOF
