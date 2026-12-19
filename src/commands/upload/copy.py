"""Copy raw PDFs into a module directory."""

import shutil
import sys
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[3] / "data"


def copy_pdfs(module: str, source_dir: Path) -> bool:
    """Copy immediate PDF files into a module's raw directory.

    Existing PDFs with the same filename are overwritten. Source files remain
    intact. Report the copy summary and individual failures.

    Returns:
        True if no file copies failed.

    Raises:
        ValueError: If the module name or source directory is invalid.
        OSError: If the destination cannot be created or the source listed.
    """
    if not module.strip() or module in {".", ".."} or "/" in module or "\\" in module:
        raise ValueError("Module must be a single directory name.")

    source_dir = Path(source_dir)
    if not source_dir.is_dir():
        raise ValueError(f"Source directory does not exist: {source_dir}")

    raw_dir = DATA_DIR / module / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    copied_count = 0
    total_count = 0
    failures: dict[str, str] = {}
    for source in sorted(source_dir.iterdir()):
        total_count += 1
        if not source.is_file() or source.suffix.lower() != ".pdf":
            print("This file is not a pdf?")
            continue
        try:
            shutil.copy2(source, raw_dir / source.name)
        except (OSError, shutil.Error) as error:
            failures[source.name] = str(error)
        else:
            copied_count += 1

    print(f"Copied {copied_count}/{total_count} PDF(s) to module {module}.")

    for filename, message in failures.items():
        print(f"Failed to copy {filename}: {message}", file=sys.stderr)

    return not failures
