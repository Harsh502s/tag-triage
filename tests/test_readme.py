from tagtriage import config
from tagtriage.readme import fill


def test_readme_matches_reports():
    text = (config.ROOT / "README.md").read_text(encoding="utf-8")
    assert fill(text) == text, "run: python -m tagtriage.readme"
