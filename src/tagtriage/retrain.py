"""One command to rebuild data, models, reports and the served model.

The LLM comparison is separate (`python -m tagtriage.llm_eval`): it needs API keys.
"""

import subprocess
import sys

STEPS = ["data", "baselines", "transformer", "export", "autonomy", "monitor", "readme"]


def main() -> None:
    """Run each phase in its own process and stop at the first failure."""
    for step in STEPS:
        print(f"== {step}", flush=True)
        subprocess.run([sys.executable, "-m", f"tagtriage.{step}"], check=True)


if __name__ == "__main__":
    main()
