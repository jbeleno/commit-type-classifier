"""What each command does; ``cli`` reads the options."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from commit_type import hook
from commit_type.audit import Audit, audit, describe_audit
from commit_type.git import history, is_repository, staged_diff
from commit_type.model import Suggestion, default_model
from commit_type.wording import describe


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
    acts = "the hook writes it" if suggestion.sure else "only a suggestion"
    print(f"{hook.summary(suggestion)}  [{acts}]")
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
