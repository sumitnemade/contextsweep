#!/usr/bin/env python3
"""Generate a minimal CycloneDX 1.5 SBOM for contextsweep — zero dependencies
by design, so the SBOM is the package itself plus its artifacts.

Usage: python scripts/make_sbom.py [--dist DIR]
Output: <dist>/sbom.cdx.json (wheel + sdist SHA-256 hashes included).

Run after `python -m build`; the CI release job uploads it alongside the
artifacts so procurement checklists (SLSA/Sigstore questionnaires) have a
machine-readable component list.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
            text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dist", default=str(ROOT / "dist"))
    args = ap.parse_args()
    dist = Path(args.dist)

    sys.path.insert(0, str(ROOT))
    from contextsweep import __version__

    artifacts = []
    for pattern in ("*.whl", "*.tar.gz"):
        for path in sorted(dist.glob(pattern)):
            artifacts.append({
                "type": "library",
                "name": f"contextsweep ({'wheel' if path.suffix == '.whl' else 'sdist'})",
                "version": __version__,
                "purl": f"pkg:pypi/contextsweep@{__version__}",
                "hashes": [{"alg": "SHA-256", "content": _sha256(path)}],
            })
    if not artifacts:
        print("no dist/ artifacts found — run `python -m build` first",
              file=sys.stderr)
        return 1

    bom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": f"urn:uuid:{uuid.uuid4()}",
        "version": 1,
        "metadata": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "component": {
                "type": "application",
                "name": "contextsweep",
                "version": __version__,
                "purl": f"pkg:pypi/contextsweep@{__version__}",
                "properties": [
                    {"name": "contextsweep:git_commit", "value": _git_commit()},
                    {"name": "contextsweep:runtime_dependencies",
                     "value": "0 (Python standard library only — the "
                              "dependency list is empty by design)"},
                    {"name": "contextsweep:python_requires", "value": ">=3.10"},
                ],
            },
            "tools": {"components": [{
                "type": "application",
                "name": "make_sbom.py",
                "version": "1.0",
            }]},
        },
        "components": artifacts,
    }
    out = dist / "sbom.cdx.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(bom, fh, indent=2)
        fh.write("\n")
    print(f"SBOM written: {out} ({len(artifacts)} artifacts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
