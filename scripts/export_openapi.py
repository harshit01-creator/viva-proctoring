"""Export FastAPI OpenAPI schema to docs/openapi.json and docs/openapi.yaml."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.main import create_app  # noqa: E402


def export_openapi_specs(docs_dir: Path = Path("docs")) -> tuple[Path, Path]:
    """Generate docs/openapi.json and docs/openapi.yaml from FastAPI schema."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    app = create_app()
    schema = app.openapi()

    json_path = docs_dir / "openapi.json"
    yaml_path = docs_dir / "openapi.yaml"
    json_path.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    yaml_path.write_text(yaml.safe_dump(schema, sort_keys=False), encoding="utf-8")
    return json_path, yaml_path


if __name__ == "__main__":
    os.environ.setdefault("VIVA_SKIP_WARMUP", "1")
    os.environ.setdefault("VIVA_DEV_MODE", "1")
    jp, yp = export_openapi_specs()
    print(f"Exported {jp} and {yp}")
