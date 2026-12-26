"""Phase 3: fine-tune a small encoder with a sigmoid head, with BCE and asymmetric loss."""

import time

import numpy as np
import torch
from torch.nn import functional as F

from . import config, report
from .data import load
from .labels import binarize
from .metrics import best_threshold, evaluate, propensities

MODEL = "distilbert-base-uncased"
MAX_LEN = 384
BATCH = 32
LR = 5e-5
EPOCHS = 12
PATIENCE = 2
SELECT = ("macro_f1", "psp@3", "p@3")  # validation metrics averaged to pick epoch and run


def asymmetric_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma_pos: float = 0.0,
    gamma_neg: float = 4.0,
    clip: float = 0.05,
) -> torch.Tensor:
    """Asymmetric loss (Ridnik et al., 2021): down-weights easy negatives. Mean over all cells."""
    logits = logits.float()
    p = torch.sigmoid(logits)
    p_neg = (p - clip).clamp(min=0)
    log_pos = F.logsigmoid(logits)
    # log(1 - p_neg); without clipping use logsigmoid, which stays finite for large logits
    log_neg = torch.log1p(-p_neg) if clip > 0 else F.logsigmoid(-logits)
    pos = targets * (1 - p) ** gamma_pos * log_pos
    neg = (1 - targets) * p_neg**gamma_neg * log_neg
    return -(pos + neg).mean()


def bce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Plain binary cross-entropy, mean over all cells."""
    return F.binary_cross_entropy_with_logits(logits.float(), targets)


LOSSES = {"bce": bce_loss, "asl": asymmetric_loss}


def selection_score(metrics: dict) -> float:
    """Single number used to compare epochs and runs on validation."""
    return sum(metrics[k] for k in SELECT) / len(SELECT)


def length_grouped(lengths: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Shuffled row order in which each batch holds similar lengths, to waste less on padding."""
    order = rng.permutation(len(lengths))
    pool = BATCH * 50
    order = np.concatenate(
        [
            chunk[np.argsort(lengths[chunk], kind="stable")]
            for chunk in (order[i : i + pool] for i in range(0, len(order), pool))
        ]
    )
    full = len(order) // BATCH * BATCH
    shuffled = rng.permutation(order[:full].reshape(-1, BATCH)).ravel()
    return np.concatenate([shuffled, order[full:]])


def batches(ids: list[list[int]], order, pad_id: int, device: str):
    """Yield (row indices, input_ids, attention_mask), padded to the longest row in the batch."""
    for start in range(0, len(order), BATCH):
        rows = order[start : start + BATCH]
        width = max(len(ids[i]) for i in rows)
        x = torch.full((len(rows), width), pad_id, dtype=torch.long)
        mask = torch.zeros_like(x)
        for j, i in enumerate(rows):
            x[j, : len(ids[i])] = torch.tensor(ids[i])
            mask[j, : len(ids[i])] = 1
        yield rows, x.to(device), mask.to(device)


@torch.inference_mode()
def predict(model, ids, pad_id: int, device: str) -> np.ndarray:
    """Logits in the original row order."""
    model.eval()
    out = []
    for _, x, mask in batches(ids, range(len(ids)), pad_id, device):
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            out.append(model(input_ids=x, attention_mask=mask).logits.float().cpu())
    return torch.cat(out).numpy().astype(np.float32)


def train_run(name, ids, y, vocab, pad_id, prop, device):
    """Train with one loss, keep the best validation epoch; return (summary, state, logits)."""
    import mlflow
    from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

    torch.manual_seed(config.SEED)
    rng = np.random.default_rng(config.SEED)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL,
        num_labels=len(vocab),
        problem_type="multi_label_classification",
        id2label=dict(enumerate(vocab)),
        label2id={t: i for i, t in enumerate(vocab)},
        dtype=torch.float32,
    ).to(device)
    # start every tag at its training frequency instead of probability 0.5
    with torch.no_grad():
        prior = torch.from_numpy(y["train"].mean(0)).float()
        model.classifier.bias.copy_(torch.logit(prior, eps=1e-6))
    lengths = np.array([len(row) for row in ids["train"]])
    steps = EPOCHS * -(-len(ids["train"]) // BATCH)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 20, steps)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    y_train = torch.from_numpy(y["train"]).float()
    loss_fn = LOSSES[name]
    best = None

    with mlflow.start_run(run_name=name):
        mlflow.log_params(
            {"model": MODEL, "loss": name, "max_len": MAX_LEN, "batch": BATCH, "lr": LR,
             "epochs": EPOCHS, "patience": PATIENCE, "seed": config.SEED}
        )  # fmt: skip
        start = time.perf_counter()
        for epoch in range(1, EPOCHS + 1):
            model.train()
            total = 0.0
            order = length_grouped(lengths, rng)
            for rows, x, mask in batches(ids["train"], order, pad_id, device):
                with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                    logits = model(input_ids=x, attention_mask=mask).logits
                loss = loss_fn(logits, y_train[rows].to(device))
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                schedule.step()
                total += loss.item() * len(rows)

            val = predict(model, ids["val"], pad_id, device)
            threshold = best_threshold(y["val"], val)
            metrics = evaluate(y["val"], val, threshold, prop)
            score = selection_score(metrics)
            train_loss = total / len(order)
            mlflow.log_metrics(
                {f"val_{k.replace('@', '_at_')}": v for k, v in metrics.items()}
                | {"train_loss": train_loss, "val_score": score},
                step=epoch,
            )
            print(f"{name} epoch {epoch}: loss {train_loss:.5f} {metrics}", flush=True)
            if best is None or score > best["score"]:
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best = {"score": score, "epoch": epoch, "threshold": threshold,
                        "val": metrics, "logits": val, "state": state}  # fmt: skip
            elif epoch - best["epoch"] >= PATIENCE:
                break
        train_s = round(time.perf_counter() - start)

        model.load_state_dict(best["state"])
        scores = {"val": best["logits"], "test": predict(model, ids["test"], pad_id, device)}
        test = evaluate(y["test"], scores["test"], best["threshold"], prop)
        mlflow.log_metrics({f"test_{k.replace('@', '_at_')}": v for k, v in test.items()})
        mlflow.log_metrics({"best_epoch": best["epoch"], "train_s": train_s})

    summary = {
        "val_score": round(best["score"], 4),
        "best_epoch": best["epoch"],
        "epochs_run": epoch,
        "train_s": train_s,
        "logit_threshold": round(best["threshold"], 4),
        "val": best["val"],
        "test": test,
    }
    return summary, best["state"], scores


def main() -> None:
    """Train both losses, pick one on validation, save the model, logits and report."""
    import mlflow
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

    set_seed(config.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        raise SystemExit("no CUDA GPU: training on CPU is not practical")

    splits = {name: load(name) for name in ("train", "val", "test")}
    vocab = splits["train"][1]
    y = {k: binarize(df["tags"], vocab) for k, (df, _) in splits.items()}
    prop = propensities(y["train"])
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    ids = {
        k: tokenizer(df["text"].tolist(), truncation=True, max_length=MAX_LEN)["input_ids"]
        for k, (df, _) in splits.items()
    }

    mlflow.set_tracking_uri(f"sqlite:///{(config.ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("phase3-transformer")
    runs = {
        name: train_run(name, ids, y, vocab, tokenizer.pad_token_id, prop, device)
        for name in LOSSES
    }
    chosen = max(runs, key=lambda n: runs[n][0]["val_score"])
    _, state, scores = runs[chosen]

    out = config.ARTIFACTS / "transformer"
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL,
        num_labels=len(vocab),
        problem_type="multi_label_classification",
        id2label=dict(enumerate(vocab)),
        label2id={t: i for i, t in enumerate(vocab)},
        dtype=torch.float32,
    )
    model.load_state_dict(state)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    np.savez_compressed(config.ARTIFACTS / "scores_transformer.npz", **scores)

    report.write(
        "03_transformer",
        {
            "model": MODEL,
            "max_len": MAX_LEN,
            "batch": BATCH,
            "lr": LR,
            "max_epochs": EPOCHS,
            "patience": PATIENCE,
            "seed": config.SEED,
            "gpu": torch.cuda.get_device_name(0),
            "tags": len(vocab),
            "selection": f"mean of validation {', '.join(SELECT)}",
            "chosen": chosen,
            "runs": {name: summary for name, (summary, _, _) in runs.items()},
        },
    )


if __name__ == "__main__":
    main()
