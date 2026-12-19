"""Command-line entry point for Stubby."""

import argparse
import sys
from pathlib import Path

from src.commands.upload import upload


def main() -> int:
    """Parse subcommands, invoke the API, and return an exit status."""
    parser = argparse.ArgumentParser(description="Stubby study assistant.")
    commands = parser.add_subparsers(dest="command", required=True)

    upload_parser = commands.add_parser("upload", help="Copy PDFs into a module.")
    upload_parser.add_argument("--module", required=True, help="Module identifier.")
    upload_parser.add_argument(
        "source_dir",
        type=Path,
        metavar="SOURCE_DIR",
        help="Copy PDFs from this directory into the module's raw folder.",
    )

    ask_parser = commands.add_parser("ask", help="Ask a question (not implemented).")
    ask_parser.add_argument("--module", required=True, help="Module identifier.")
    ask_parser.add_argument("--provider", required=True, choices=("local", "openai"))
    ask_parser.add_argument("--model", required=True, help="Provider model name.")
    ask_parser.add_argument("--teacher", action="store_true")
    ask_parser.add_argument("--exam", action="store_true")
    ask_parser.add_argument("--notetaker", action="store_true")
    ask_parser.add_argument("question", metavar="QUESTION")
    args = parser.parse_args()

    if args.command == "ask":
        print("Error: The ask command is not implemented yet.", file=sys.stderr)
        return 1

    try:
        is_successful = upload(module=args.module, source_dir=args.source_dir)
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    return 0 if is_successful else 1


if __name__ == "__main__":
    raise SystemExit(main())
