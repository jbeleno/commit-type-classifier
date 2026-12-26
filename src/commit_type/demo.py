"""Serve the web demo and open it in the browser."""

from __future__ import annotations

import socket
from importlib.util import find_spec
from pathlib import Path

PAGE = Path(__file__).parent / "app" / "main.py"

_THEME = {
    "base": "dark",
    "primaryColor": "#38bdf8",
    "backgroundColor": "#0f172a",
    "secondaryBackgroundColor": "#0b1220",
    "textColor": "#e2e8f0",
    "borderColor": "#475569",
    "codeBackgroundColor": "#0b1220",
    "font": "ui-sans-serif, system-ui, sans-serif",
    "codeFont": "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
    "baseRadius": "4px",
}


def run(port: int) -> None:
    if find_spec("streamlit") is None:
        raise ValueError("the demo needs its extra packages: uv tool install '.[demo]'")
    with socket.socket() as probe:
        if probe.connect_ex(("localhost", port)) == 0:
            raise ValueError(f"port {port} is taken: close the other demo or choose a --port")
    from streamlit.web import cli

    print(f"The demo is at http://localhost:{port} (Ctrl+C to close it)", flush=True)
    # In this same process: closing the command has to free the port.
    cli.main(arguments(port), prog_name="commit-type demo")


def arguments(port: int) -> list[str]:
    options = {f"theme.{name}": value for name, value in _THEME.items()} | {
        "server.port": str(port),
        # The demo reads any folder it is asked for: only this computer may ask.
        "server.address": "localhost",
        "browser.gatherUsageStats": "false",
        "client.toolbarMode": "viewer",
        # Streamlit would ask for an email before the first launch, and advertise on the page.
        "server.showEmailPrompt": "false",
        "logger.hideWelcomeMessage": "true",
    }
    return [
        "run",
        str(PAGE),
        *(f"--{name}={value}" for name, value in options.items()),
    ]
