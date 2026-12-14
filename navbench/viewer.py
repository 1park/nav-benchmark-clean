"""Standalone HTML export. The report requires no server or external assets."""

import json
from pathlib import Path


def render(result, target):
    data = json.dumps(result, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    Path(target).write_text(template.replace("__NAVBENCH_RESULT__", data), encoding="utf-8")
