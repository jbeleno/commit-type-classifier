"""Command line: suggest a type, audit a repository, install the hook, open the demo."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from commit_type import commands


def main(arguments: list[str] | None = None) -> int:
    options = _parser().parse_args(arguments)
    try:
        return int(options.run(options))
    except BrokenPipeError:
        # Whoever was reading, such as head, has had enough.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    except (RuntimeError, OSError, ValueError) as error:
        print(f"commit-type: {error}", file=sys.stderr)
    return 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="commit-type", description=__doc__)
    choices = parser.add_subparsers(required=True, metavar="command")

    command = choices.add_parser("suggest", help="type of what is staged, or of a message")
    command.add_argument("-m", "--message", default="", help="the message, without its type")
    command.add_argument("--diff", help="read this diff instead of what is staged (- for stdin)")
    command.add_argument("--json", action="store_true")
    _add_repository(command)
    command.set_defaults(run=commands.suggest)

    command = choices.add_parser("audit", help="compare the model with a repository's history")
    command.add_argument("repository", type=Path, nargs="?", default=Path())
    command.add_argument("--last", type=_positive, default=50, help="commits to read (default: 50)")
    command.add_argument("--json", action="store_true")
    command.set_defaults(run=commands.audit_repository)

    hooks = choices.add_parser("hook", help="suggest the type on every git commit")
    actions = hooks.add_subparsers(required=True, metavar="action")
    for name, function, text in (
        ("install", commands.install_hook, "add the hook to a repository"),
        ("remove", commands.remove_hook, "take it out"),
    ):
        action = actions.add_parser(name, help=text)
        _add_repository(action)
        action.set_defaults(run=function)
    action = actions.add_parser("run", help="what git calls; not meant to be typed")
    action.add_argument("message_file", type=Path)
    action.add_argument("source", nargs="?", default="")
    action.add_argument("commit", nargs="?")
    action.set_defaults(run=commands.run_hook)

    command = choices.add_parser("write", help="draft the whole message with a local LLM")
    command.add_argument("--llm", help="Ollama model (default: the first one you have)")
    command.add_argument("--diff", help="read this diff instead of what is staged (- for stdin)")
    _add_repository(command)
    command.set_defaults(run=commands.write)

    command = choices.add_parser("demo", help="open the web demo")
    command.add_argument("--port", type=_port, default=8501)
    command.set_defaults(run=commands.demo)

    command = choices.add_parser("reproduce", help="train, evaluate and write model and report")
    command.add_argument(
        "--output", type=Path, help="write here instead of the repository (with --sample, trial/)"
    )
    command.add_argument("--sample", type=_positive, help="use only this many commits, to try it")
    command.set_defaults(run=commands.reproduce)

    command = choices.add_parser("elsewhere", help="try the model on sixteen public repositories")
    command.add_argument("folder", type=Path, help="where to download them, about 200 MB")
    command.set_defaults(run=commands.elsewhere)
    return parser


def _add_repository(command: argparse.ArgumentParser) -> None:
    command.add_argument("--repository", type=Path, default=Path(), help="default: this folder")


def _positive(text: str) -> int:
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return number


def _port(text: str) -> int:
    number = _positive(text)
    if number > 65_535:
        raise argparse.ArgumentTypeError("must be 65535 or less")
    return number
