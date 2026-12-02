"""Copy the Unity harness (exeu6 Assets/Experiences/Bowling/Scripts/Sim) into unity/Sim (plan §3.4).

Copies *.cs and *.asmdef (no .meta files) and writes unity/SNAPSHOT.md with the exeu6 commit, a
dirty flag and a SHA-256 per file. Run at milestones (end of WP1, before README results).

    python scripts/snapshot_unity.py [--exeu6 D:/Source/WebXR/exeu6]
"""

import argparse
import hashlib
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SIM = Path("Assets/Experiences/Bowling/Scripts/Sim")


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exeu6", type=Path, default=REPO.parents[2])
    args = parser.parse_args()
    src = args.exeu6 / SIM
    if not src.is_dir():
        raise SystemExit(f"{src} not found")
    dst = REPO / "unity" / "Sim"
    if dst.exists():
        shutil.rmtree(dst)
    files = sorted(p for p in src.rglob("*") if p.suffix in (".cs", ".asmdef"))
    lines = []
    for f in files:
        rel = f.relative_to(src)
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst / rel)
        lines.append(f"| `{rel.as_posix()}` | `{hashlib.sha256(f.read_bytes()).hexdigest()[:16]}` |")
    commit = git(args.exeu6, "rev-parse", "HEAD")
    dirty = bool(git(args.exeu6, "status", "--porcelain", "--", SIM.as_posix()))
    (REPO / "unity" / "SNAPSHOT.md").write_text(
        "# Unity harness snapshot\n\n"
        f"Copied from exeu6 `{SIM.as_posix()}` on {datetime.now(UTC):%Y-%m-%d %H:%M} UTC.\n\n"
        f"- exeu6 commit: `{commit}`\n- harness folder had uncommitted changes: **{dirty}**\n\n"
        "| File | SHA-256 (16) |\n|---|---|\n" + "\n".join(lines) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"copied {len(files)} files to {dst} (exeu6 {commit[:10]}, dirty={dirty})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
