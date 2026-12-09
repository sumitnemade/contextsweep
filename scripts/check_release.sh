#!/usr/bin/env bash
# Build sdist+wheel, twine-check metadata, and smoke-install in a fresh venv.
# No upload. Run this before scripts/publish.sh.
set -euo pipefail
cd "$(dirname "$0")/.."

HOST_PYTHON="${HOST_PYTHON:-python3}"
VERSION="$("$HOST_PYTHON" -c "import tomllib; print(tomllib.load(open('pyproject.toml','rb'))['project']['version'])")"
BUILD_VENV="${BUILD_VENV:-/tmp/cs-build-venv}"
SMOKE_VENV="${SMOKE_VENV:-/tmp/cs-release-venv}"

echo "== clean =="
rm -rf dist build *.egg-info contextsweep.egg-info "$BUILD_VENV" "$SMOKE_VENV"

echo "== build venv + tooling =="
"$HOST_PYTHON" -m venv "$BUILD_VENV"
"$BUILD_VENV/bin/pip" install -q --upgrade pip
"$BUILD_VENV/bin/pip" install -q build twine

echo "== build ${VERSION} =="
"$BUILD_VENV/bin/python" -m build

echo "== twine check =="
"$BUILD_VENV/bin/twine" check "dist/contextsweep-${VERSION}"*

echo "== wheel contents =="
"$HOST_PYTHON" - "$VERSION" <<'PY'
import sys, zipfile
from pathlib import Path
version = sys.argv[1]
wheels = sorted(Path("dist").glob(f"contextsweep-{version}-*.whl"))
assert wheels, "no wheel built"
need = {
    "contextsweep/__init__.py",
    "contextsweep/manager.py",
    "contextsweep/proxy.py",
    "contextsweep/mcp_server.py",
    "contextsweep/backends/zai_backend.mjs",
}
with zipfile.ZipFile(wheels[0]) as z:
    names = set(z.namelist())
missing = sorted(need - names)
assert not missing, f"wheel missing: {missing}"
print(f"  {wheels[0].name}: {len(names)} files, required paths present")
PY

echo "== fresh venv install from wheel =="
"$HOST_PYTHON" -m venv "$SMOKE_VENV"
"$SMOKE_VENV/bin/pip" install -q --upgrade pip
"$SMOKE_VENV/bin/pip" install -q dist/contextsweep-"${VERSION}"-*.whl

echo "== CLI smoke =="
"$SMOKE_VENV/bin/python" -c "import contextsweep; assert contextsweep.__version__ == '${VERSION}', contextsweep.__version__; print('version', contextsweep.__version__)"
"$SMOKE_VENV/bin/contextsweep" --help >/dev/null
"$SMOKE_VENV/bin/contextsweep-proxy" --help >/dev/null
"$SMOKE_VENV/bin/python" -c "from contextsweep.mcp_server import main; print('mcp entry ok')"

echo
echo "RELEASE OK: contextsweep ${VERSION}"
echo "  artifacts: $(ls dist)"
echo "Next: PYPI_TOKEN=pypi-... bash scripts/publish.sh --test"
