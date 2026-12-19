"""Upload command and raw PDF copying."""

import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[3] / "data"


@dataclass(slots=True)
class UploadResult:
    """Files copied successfully and failures keyed by source filename."""

    processed: list[str] = field(default_factory=list)
    failures: dict[str, str] = field(default_factory=dict)


def copy_pdfs(module: str, source_dir: Path) -> UploadResult:
    """Copy immediate PDF files into a module's raw directory.

    Existing PDFs with the same filename are overwritten. Source files remain
    intact. Report the copy summary and individual failures.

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

    result = UploadResult()
    for source in sorted(source_dir.iterdir()):
        if not source.is_file() or source.suffix.lower() != ".pdf":
            print("This file is not a pdf?")
            continue
        try:
            shutil.copy2(source, raw_dir / source.name)
        except (OSError, shutil.Error) as error:
            result.failures[source.name] = str(error)
        else:
            result.processed.append(source.name)

    print(f"Copied {len(result.processed)} PDF(s) to module {module}.")
    for filename, message in result.failures.items():
        print(f"Failed to copy {filename}: {message}", file=sys.stderr)
    return result


def upload(module: str, source_dir: Path) -> UploadResult:
    """Upload module materials by running the raw PDF copy step."""
    return copy_pdfs(module=module, source_dir=source_dir)
