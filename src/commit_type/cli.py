"""Command line: suggest a type, audit a repository, install the hook, open the demo."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from commit_type import hook
from commit_type.audit import Audit, audit, describe_audit
from commit_type.git import history, is_repository, staged_diff
from commit_type.model import Suggestion, default_model
from commit_type.wording import describe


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


def suggest(options: argparse.Namespace) -> int:
    message = options.message.strip()
    only_message = message and not options.diff and not is_repository(options.repository)
    diff = "" if only_message else _read_diff(options)
    if not diff.strip() and not message:
        raise ValueError("nothing is staged and there is no message. Use git add, -m or --diff")
    suggestion = default_model().suggest(message, diff)
    if options.json:
        print(json.dumps(_as_dict(suggestion), indent=2))
        return 0
    print(hook.summary(suggestion) + ("" if suggestion.sure else "  [not sure]"))
    for token in suggestion.evidence:
        print(f"  - {describe(token)}")
    return 0


def audit_repository(options: argparse.Namespace) -> int:
    result = audit(history(options.repository, options.last), default_model())
    if options.json:
        print(json.dumps(_audit_as_dict(result), indent=2, ensure_ascii=False))
        return 0
    for reviewed in result.commits:
        mark = " " if not reviewed.comparable or reviewed.agrees else "!"
        declared = reviewed.declared or "-"
        print(
            f"{mark} {reviewed.commit.sha[:8]} {declared:<9} {reviewed.suggestion.label:<9}"
            f"{reviewed.suggestion.probability:>4.0%}  {reviewed.commit.subject[:70]}"
        )
    print(f"\n{describe_audit(result)}")
    return 0


def write(options: argparse.Namespace) -> int:
    from commit_type.llm.ollama import Ollama
    from commit_type.llm.write import draft_message

    ollama = Ollama()
    available = ollama.models()
    llm = options.llm or next(iter(available), None)
    if llm is None:
        raise ValueError("Ollama has no models. Get one with: ollama pull qwen2.5-coder:3b")
    print(draft_message(_read_diff(options), ollama, llm, default_model()).message)
    return 0


def install_hook(options: argparse.Namespace) -> int:
    print(f"Installed {hook.install(options.repository)}")
    return 0


def remove_hook(options: argparse.Namespace) -> int:
    print(f"Removed {hook.remove(options.repository)}")
    return 0


def run_hook(options: argparse.Namespace) -> int:
    note = hook.prepare(Path(), options.message_file, options.source, default_model())
    if note:
        print(f"commit-type: {note}", file=sys.stderr)
    return 0


def demo(options: argparse.Namespace) -> int:
    from commit_type.demo import run

    run(options.port)
    return 0


def reproduce(options: argparse.Namespace) -> int:
    from commit_type.training.reproduce import reproduce as run

    # A trial must not replace the served model with a worse one.
    output = options.output or (Path("trial") if options.sample else None)
    run(output, options.sample)
    return 0


def elsewhere(options: argparse.Namespace) -> int:
    from commit_type.training import elsewhere_report
    from commit_type.training.corpus import ROOT
    from commit_type.training.elsewhere import measure

    options.folder.mkdir(parents=True, exist_ok=True)
    found = measure(options.folder, default_model())
    elsewhere_report.write(found, ROOT / "docs", ROOT / "src" / "commit_type")
    print(f"Wrote {ROOT / 'docs' / 'other-repositories.md'}")
    return 0


def _read_diff(options: argparse.Namespace) -> str:
    if options.diff is None:
        return staged_diff(options.repository)
    if options.diff == "-":
        return sys.stdin.buffer.read().decode(errors="replace")
    return Path(options.diff).read_text(encoding="utf-8", errors="replace")


def _as_dict(suggestion: Suggestion) -> dict[str, object]:
    return {
        "type": suggestion.label,
        "sure": suggestion.sure,
        "probabilities": {k: round(v, 4) for k, v in suggestion.probabilities.items()},
        "evidence": [describe(token) for token in suggestion.evidence],
    }


def _audit_as_dict(result: Audit) -> dict[str, object]:
    return {
        "agreement": result.agreement,
        "agreement_when_sure": result.agreement_when_sure,
        "always_most_common": result.always_most_common,
        "suggested": result.suggested,
        "commits": [
            {
                "sha": reviewed.commit.sha,
                "subject": reviewed.commit.subject,
                "declared": reviewed.declared,
                **_as_dict(reviewed.suggestion),
            }
            for reviewed in result.commits
        ],
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="commit-type", description=__doc__)
    commands = parser.add_subparsers(required=True, metavar="command")

    command = commands.add_parser("suggest", help="type of what is staged, or of a message")
    command.add_argument("-m", "--message", default="", help="the message, without its type")
    command.add_argument("--diff", help="read this diff instead of what is staged (- for stdin)")
    command.add_argument("--json", action="store_true")
    _add_repository(command)
    command.set_defaults(run=suggest)

    command = commands.add_parser("audit", help="compare the model with a repository's history")
    command.add_argument("repository", type=Path, nargs="?", default=Path())
    command.add_argument("--last", type=_positive, default=50, help="commits to read (default: 50)")
    command.add_argument("--json", action="store_true")
    command.set_defaults(run=audit_repository)

    hooks = commands.add_parser("hook", help="suggest the type on every git commit")
    actions = hooks.add_subparsers(required=True, metavar="action")
    for name, function, text in (
        ("install", install_hook, "add the hook to a repository"),
        ("remove", remove_hook, "take it out"),
    ):
        action = actions.add_parser(name, help=text)
        _add_repository(action)
        action.set_defaults(run=function)
    action = actions.add_parser("run", help="what git calls; not meant to be typed")
    action.add_argument("message_file", type=Path)
    action.add_argument("source", nargs="?", default="")
    action.add_argument("commit", nargs="?")
    action.set_defaults(run=run_hook)

    command = commands.add_parser("write", help="draft the whole message with a local LLM")
    command.add_argument("--llm", help="Ollama model (default: the first one you have)")
    command.add_argument("--diff", help="read this diff instead of what is staged (- for stdin)")
    _add_repository(command)
    command.set_defaults(run=write)

    command = commands.add_parser("demo", help="open the web demo")
    command.add_argument("--port", type=_port, default=8501)
    command.set_defaults(run=demo)

    command = commands.add_parser("reproduce", help="train, evaluate and write model and report")
    command.add_argument(
        "--output", type=Path, help="write here instead of the repository (with --sample, trial/)"
    )
    command.add_argument("--sample", type=_positive, help="use only this many commits, to try it")
    command.set_defaults(run=reproduce)

    command = commands.add_parser("elsewhere", help="try the model on sixteen public repositories")
    command.add_argument("folder", type=Path, help="where to download them, about 200 MB")
    command.set_defaults(run=elsewhere)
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
