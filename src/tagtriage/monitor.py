"""Phase 7: rolling confidence and review rate, compared with the test-set values.

``python -m tagtriage.monitor`` replays data through the model into reports/07_monitoring.json.
"""

from collections import deque

WINDOW = 500
MIN_N = 50
# Absolute drift from the reference that raises the flag.
CONFIDENCE_TOLERANCE = 0.10
REVIEW_RATE_TOLERANCE = 0.15

OFF_TOPIC = [
    "How long should I boil an egg so the yolk stays soft?",
    "Why does my sourdough starter smell like vinegar?",
    "What is the best way to remove a red wine stain from a wool carpet?",
    "Can I repot a basil plant while it is flowering?",
    "How do I stop my bicycle brakes from squeaking in wet weather?",
    "Is it safe to fly with a two month old baby?",
    "Which chess opening should a beginner learn against 1.d4?",
    "How often should acoustic guitar strings be replaced?",
    "Why is there condensation inside my double glazed windows?",
    "What visa do I need to visit Japan for two weeks?",
    "How can I train my puppy to stop chewing shoes?",
    "What grit sandpaper should I use before painting an oak table?",
    "Did the Romans use concrete under water?",
    "How do I calculate the tip when splitting a restaurant bill?",
    "Why do my knees hurt after running downhill?",
    "Can a landlord keep my deposit for normal wear and tear?",
    "What is the difference between a latte and a flat white?",
    "How do I prune an apple tree in winter?",
    "Why does bread go stale faster in the fridge?",
    "Which tyre pressure is right for a fully loaded hatchback?",
]


class Monitor:
    """In-memory window of recent requests; it resets when the service restarts."""

    def __init__(self, reference: dict, window: int = WINDOW, min_n: int = MIN_N):
        self.reference = reference
        self.min_n = min_n
        self.seen: deque[tuple[float, bool]] = deque(maxlen=window)

    def add(self, confidence: float, decision: str) -> None:
        """Record one request."""
        self.seen.append((confidence, decision == "review"))

    def stats(self) -> dict:
        """Window averages and whether they moved away from the reference."""
        seen = list(self.seen)
        n = len(seen)
        out = {
            "n": n,
            "window": self.seen.maxlen,
            "min_n": self.min_n,
            "reference": self.reference,
            "mean_confidence": None,
            "review_rate": None,
            "shifted": False,
        }
        if n:
            mean = sum(c for c, _ in seen) / n
            rate = sum(r for _, r in seen) / n
            out["mean_confidence"] = round(mean, 4)
            out["review_rate"] = round(rate, 4)
            out["shifted"] = n >= self.min_n and (
                abs(mean - self.reference["mean_confidence"]) > CONFIDENCE_TOLERANCE
                or abs(rate - self.reference["review_rate"]) > REVIEW_RATE_TOLERANCE
            )
        return out


def replay(tagger, texts: list[str]) -> dict:
    """Stats after sending every text through the tagger."""
    monitor = Monitor(tagger.reference, window=len(texts), min_n=min(MIN_N, len(texts)))
    for text in texts:
        result = tagger.predict(text)
        monitor.add(result["confidence"], result["decision"])
    out = monitor.stats()
    del out["reference"]
    return out


def main() -> None:
    """Replay validation questions and two shifted inputs."""
    import pandas as pd

    from . import config, report, serving

    directory = serving.model_dir()
    tagger = serving.Tagger(directory)
    val = pd.read_parquet(config.PROCESSED / "val.parquet")
    val = val.sample(min(WINDOW, len(val)), random_state=config.SEED)
    report.write(
        "07_monitoring",
        {
            "reference": tagger.reference,
            "tolerance": {
                "mean_confidence": CONFIDENCE_TOLERANCE,
                "review_rate": REVIEW_RATE_TOLERANCE,
            },
            "in_distribution_val": replay(tagger, val["text"].tolist()),
            "shifted_title_only_val": replay(tagger, val["title"].tolist()),
            "shifted_off_topic": replay(tagger, OFF_TOPIC),
        },
    )


if __name__ == "__main__":
    main()
