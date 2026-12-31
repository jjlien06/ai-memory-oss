"""Build a deterministic Python executable with no third-party build tools."""

from __future__ import annotations

import argparse
import hashlib
import io
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def add_file(archive: zipfile.ZipFile, name: str, data: bytes, *, executable: bool = False) -> None:
    info = zipfile.ZipInfo(name)
    info.create_system = 3
    info.external_attr = (0o100755 if executable else 0o100644) << 16
    archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)


def build(output: Path) -> None:
    package = ROOT / "ai_memory"
    payload = io.BytesIO()
    payload.write(b"#!/usr/bin/env python3\n")
    # Only package runtime modules and the license.
    with zipfile.ZipFile(payload, "w") as archive:
        for name, path in [
            ("__main__.py", package / "__main__.py"),
            ("LICENSE", ROOT / "LICENSE"),
            *((f"ai_memory/{p.name}", p) for p in sorted(package.glob("*.py"))),
        ]:
            add_file(archive, name, path.read_bytes())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(payload.getvalue())
    output.chmod(0o755)
    digest = hashlib.sha256(payload.getvalue()).hexdigest()
    checksum = output.with_suffix(".pyz.sha256")
    checksum.write_text(f"{digest}  {output.name}\n", encoding="ascii")
    print(f"{output} ({output.stat().st_size:,} bytes)")
    bundle = output.parent / "ai-memory-portable.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        add_file(archive, "ai-memory-portable/ai-memory.pyz", payload.getvalue(), executable=True)
        add_file(archive, "ai-memory-portable/ai-memory.pyz.sha256", f"{digest}  ai-memory.pyz\n".encode())
        add_file(archive, "ai-memory-portable/START-HERE.txt", (ROOT / "docs/portable.txt").read_bytes())
        for guide in ("guide.md", "history.md", "forget.md", "projects.md"):
            add_file(archive, "ai-memory-portable/" + guide, (ROOT / "docs" / guide).read_bytes())
        add_file(archive, "ai-memory-portable/LICENSE", (ROOT / "LICENSE").read_bytes())
    print(f"{bundle} ({bundle.stat().st_size:,} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / "ai-memory.pyz")
    build(parser.parse_args().output)
