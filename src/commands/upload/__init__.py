"""Upload command orchestration."""

from pathlib import Path

from src.commands.upload.copy import UploadResult, copy_pdfs


def upload(module: str, source_dir: Path) -> UploadResult:
    """Upload module materials by running the raw PDF copy step."""
    return copy_pdfs(module=module, source_dir=source_dir)
