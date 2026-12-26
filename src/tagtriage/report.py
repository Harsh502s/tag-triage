"""Write phase numbers to reports/."""

import json

from . import config


def write(name: str, payload: dict) -> None:
    """Save payload as reports/<name>.json and print it."""
    config.REPORTS.mkdir(exist_ok=True)
    text = json.dumps(payload, indent=2)
    (config.REPORTS / f"{name}.json").write_text(text + "\n", encoding="utf-8")
    print(text)
