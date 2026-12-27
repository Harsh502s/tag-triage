# tag-triage

Tags Stack Exchange data science and AI questions on its own when it is confident, and sends the
rest to a person. A rebuild of
[Autonomous-Text-Tagging-System](https://github.com/Harsh502s/Autonomous-Text-Tagging-System).

Live: https://tag-triage.onrender.com (API docs at `/docs`, review page at `/review`). Free hosting,
so the first request after a pause can take about a minute.

## Results

<!-- results:start -->
**The served model auto-tags 23.0% of test questions at 91.0% precision** (95% interval: coverage 22.0% to 24.2%, precision 89.2% to 92.5%). The rest goes to review.

Data: 48,790 questions (39,032 train, 4,879 validation, 4,879 test), 284 tags with at least 80 training examples.

### Tagging quality (test set)

| Model | P@1 | P@3 | PSP@3 | Micro-F1 | Macro-F1 |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.638 | 0.433 | 0.572 | 0.513 | 0.409 |
| Nearest-neighbour vote | 0.592 | 0.396 | 0.511 | 0.478 | 0.350 |
| DistilBERT + asymmetric loss | 0.682 | 0.446 | 0.609 | 0.543 | 0.471 |

### Autonomy (test set)

Thresholds are chosen on validation only. The last column picks the cut-off on the test set itself, so it is an upper reference and not something a deployed system gets.

| Model | Coverage | Precision | Coverage at 90%, cut-off read off test |
|---|---|---|---|
| TF-IDF + logistic regression | 5.5% | 92.5% | 16.6% |
| Nearest-neighbour vote | 9.2% | 91.0% | 10.7% |
| DistilBERT + asymmetric loss | 23.6% | 90.5% | 31.9% |
| Same, int8 ONNX (served) | 23.0% | 91.0% | 25.9% |

An auto-tagged question gets 1.01 tags on average.

![precision against coverage](reports/05_precision_coverage.png)

### LLM comparison (same test questions)

The LLM picks from a 35-tag shortlist (recall 93.5%) and reads the first 1,000 characters of each question.

| Model | Questions | Precision | Recall | Micro-F1 | Seconds per 10 | Tokens |
|---|---|---|---|---|---|---|
| gemini-3.5-flash-lite | 500 | 0.340 | 0.604 | 0.435 | 1.38 | 170,581 |
| openai/gpt-oss-120b (partial, quota) | 490 | 0.331 | 0.530 | 0.407 | 1.43 | 180,220 |
| TF-IDF + logistic regression | 500 | 0.532 | 0.517 | 0.524 | - | 0 |
| DistilBERT + asymmetric loss | 500 | 0.570 | 0.528 | 0.548 | - | 0 |

### Served model

int8 ONNX, 68 MB, 173 MB resident memory, median 76 ms per question on one thread (measured on a laptop, not on Render).
<!-- results:end -->

## Run it

Python 3.12, and a CUDA GPU for training.

```bash
python -m venv .venv
.venv/Scripts/activate            # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[train,serve,dev]"

python -m tagtriage.retrain       # data, models, reports, served model, this README
pytest
uvicorn tagtriage.api:app         # API docs at /docs, review page at /review
```

The LLM comparison needs `GEMINI_API_KEY` and `GROQ_API_KEY` (in the environment, or in a file
named by `LLM_ENV_FILE`): `python -m tagtriage.llm_eval`. Model replies are cached in
`artifacts/llm_cache/`, so a rerun costs no calls.

## API

`POST /tag` with `{"title": "...", "body": "..."}` returns the tags to apply, suggestions, a
confidence and a decision (`auto` or `review`). `GET /stats` compares recent confidence and review
rate with the test-set values and flags a shift.

## Deploy

The Docker image holds no model. Set `MODEL_URL` to a base URL holding `model.onnx`,
`tokenizer.json` and `serving.json`, or mount that folder at `/app/artifacts/serving`.
`render.yaml` describes the Render service.

## Limits

- Precision is measured against the tags the asker chose, which are often incomplete.
- The data has no dates, so the split is random (stratified), not a forecast of later questions.
- Coverage is very sensitive to the threshold near 90% precision.
- The shift check catches off-topic input; it did not flag questions cut down to their titles.
- The int8 model is already small enough for Render free, so it was not distilled.
- On Render free the review queue and saved corrections are lost on restart.

## Data

Stack Exchange questions scraped for the original project, licensed
[CC BY-SA](https://creativecommons.org/licenses/by-sa/4.0/) by their authors. The pipeline
downloads them from a pinned commit of the old repository and checks the file hash.
