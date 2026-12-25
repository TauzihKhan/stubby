"""Command-line entry point for Stubby."""

import argparse
import sys
from pathlib import Path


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

    ask_parser = commands.add_parser("ask", help="Ask a module question.")
    ask_parser.add_argument("--module", required=True, help="Module identifier.")
    ask_parser.add_argument("--model", required=True, help="Local Ollama model name.")
    ask_parser.add_argument("--teacher", action="store_true")
    ask_parser.add_argument("--exam", action="store_true")
    ask_parser.add_argument("--notetaker", action="store_true")
    ask_parser.add_argument("question", metavar="QUESTION")
    args = parser.parse_args()

    try:
        if args.command == "ask":
            from src.commands.ask import AskResponse, ask

            modes = [
                mode for mode in ("teacher", "exam", "notetaker") if getattr(args, mode)
            ]
            response: AskResponse = ask(
                question=args.question,
                module=args.module,
                model=args.model,
                modes=modes or None,
            )

            agent_answer = response.answer
            agent_sources = response.sources

            print(response.clarification or agent_answer)

            if agent_sources:
                print("\nSources:")
                for source in response.sources:
                    print(f"- {source.filename}, p. {source.page}")
            return 0

        from src.commands.upload import upload

        is_successful = upload(module=args.module, source_dir=args.source_dir)
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    return 0 if is_successful else 1


if __name__ == "__main__":
    raise SystemExit(main())
