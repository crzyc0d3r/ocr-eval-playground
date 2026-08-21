# Open-Source OCR Playground

A **100% local** app for comparing open-source OCR models side by side. Upload a
document (or use a bundled sample), add the ground-truth transcription, run every
engine, and get a scored leaderboard combining **deterministic text metrics**
(CER / WER / similarity) with an optional **LLM-as-a-judge** correctness score
(DeepEval's [G-Eval](https://github.com/confident-ai/deepeval)).

The engines compared are all open-source, self-hostable OCR / document-VLM models:

| Engine | Project |
| --- | --- |
| **Datalab Chandra** | https://github.com/datalab-to/chandra |
| **DeepSeek-OCR** | https://github.com/deepseek-ai/DeepSeek-OCR |
| **Qwen3-VL** | https://github.com/QwenLM/Qwen3-VL |
| **dots.ocr** | https://github.com/rednote-hilab/dots.ocr |
| **Granite Docling** | https://huggingface.co/ibm-granite/granite-docling-258M |

## Why

Picking an OCR model is an empirical question: accuracy, layout fidelity, speed
and licensing all trade off differently per document type. This playground gives
you a repeatable harness to run several models over the *same* page and rank them
on the *same* metrics, entirely on your own machine.

### Runs offline out of the box

The heavy OCR models (multi-GB torch / transformers / vLLM stacks) and the LLM
judge are **optional**. Every engine adapter is import-guarded, so with no heavy
dependencies installed the app falls back to built-in **mock engines** — a set of
deterministic "quality tiers" that simulate OCR output — and a deterministic
**mock judge**. This lets you exercise the full scoring / ranking / UI pipeline,
and the whole test-suite, with zero downloads and no network access. Install the
real engines when you want real numbers (see [Installing real engines](#installing-real-engines)).

## Code map

```
ocr-eval-playground/
├── app.py                       # Streamlit UI: pick doc, run engines, show leaderboard
├── run_eval.py                  # Headless CLI runner (offline by default)
├── requirements.txt             # Light deps: streamlit, pandas, Pillow, pytest
├── requirements-engines.txt     # Optional heavy deps (torch, transformers, deepeval, ...)
├── .env.example                 # Judge/API config template (copy to .env)
├── pytest.ini                   # Test configuration
├── ocreval/                     # Core package (stdlib-only import surface)
│   ├── __init__.py              #   Public API re-exports
│   ├── config.py                #   Document / EngineScore dataclasses, composite score, env helpers
│   ├── evaluator.py             #   Orchestrates run -> metrics -> judge -> ranked leaderboard
│   ├── report.py                #   Format results as rows / Markdown table / winner
│   ├── samples.py               #   Load bundled JSON samples into Document objects
│   ├── engines/                 #   OCR engine adapters
│   │   ├── __init__.py          #     Registry: discovery, availability gating, mock fallback
│   │   ├── base.py              #     OCREngine ABC + RawOutput; centralises timing & error capture
│   │   ├── mock.py              #     MockEngine: deterministic offline OCR simulation + tiers
│   │   ├── chandra.py           #     Datalab Chandra adapter        (optional import)
│   │   ├── deepseek_ocr.py      #     DeepSeek-OCR adapter           (optional import)
│   │   ├── qwen3_vl.py          #     Qwen3-VL adapter               (optional import)
│   │   ├── dots_ocr.py          #     dots.ocr adapter               (optional import)
│   │   └── granite_docling.py   #     Granite Docling adapter        (optional import)
│   └── metrics/                 #   Scoring
│       ├── __init__.py          #     Metric re-exports
│       ├── text_metrics.py      #     Pure-stdlib CER, WER, edit distance, similarity, Jaccard
│       └── geval.py             #     DeepEval G-Eval wrapper + deterministic MockJudge fallback
├── data/samples/                # Bundled ground-truth documents (JSON)
│   ├── invoice.json
│   └── research_note.json
└── tests/                       # Offline test-suite (stdlib + pytest only)
    ├── test_text_metrics.py     #   Metric correctness & bounds
    ├── test_engines.py          #   Mock determinism, registry, availability gating
    ├── test_geval_mock.py       #   Mock judge monotonicity & judge selection
    └── test_evaluator.py        #   End-to-end: accurate engine wins, failures are non-fatal
```

## Architecture / data flow

```mermaid
flowchart TD
    A[Document<br/>image_path + ground_truth] --> B{Engine registry<br/>ocreval.engines}
    B -->|real deps installed| C[Real engines<br/>Chandra / DeepSeek-OCR /<br/>Qwen3-VL / dots.ocr / Granite Docling]
    B -->|offline fallback| D[Mock engines<br/>accurate / balanced / fast tiers]
    C --> E[RawOutput<br/>text + latency + ok/error]
    D --> E
    E --> F[Text metrics<br/>CER · WER · similarity · Jaccard]
    E --> G{Judge}
    G -->|deepeval + OPENAI_API_KEY| H[G-Eval<br/>LLM-as-a-judge]
    G -->|offline / forced| I[MockJudge<br/>deterministic]
    F --> J[EngineScore]
    H --> J
    I --> J
    J --> K[Composite score<br/>0.6·G-Eval + 0.3·sim + 0.1·jaccard]
    K --> L[Ranked leaderboard]
    L --> M[Streamlit UI / CLI table]
```

Per engine, the evaluator: (1) runs the engine and captures text + latency +
errors; (2) computes deterministic text metrics against the ground truth; (3)
asks the judge for a semantic correctness score; (4) blends everything into a
single `composite` used to rank the leaderboard. A crashing engine becomes a
scored-zero row instead of taking down the comparison.

## Quickstart (offline)

No heavy dependencies required.

```bash
# 1. (optional) create a venv
python3 -m venv .venv && source .venv/bin/activate

# 2. install light deps (only pytest is needed for tests; streamlit/pandas for the UI)
pip install -r requirements.txt

# 3. run the offline CLI over a bundled sample
python run_eval.py --doc data/samples/invoice.json

# 4. show which real engines are installed
python run_eval.py --list-engines

# 5. launch the UI
streamlit run app.py
```

Example CLI output (offline mock engines + mock judge):

```
| Rank | Engine        | Score  | G-Eval | CER    | WER    | Similarity | Latency (s) | Status |
| 1    | mock-accurate | 0.9882 | 0.9876 | 0.0032 | 0.0156 | 0.9968     | 0.0002      | ok     |
| 2    | mock-balanced | 0.8385 | 0.8322 | 0.0730 | 0.2656 | 0.9270     | 0.0001      | ok     |
| 3    | mock-fast     | 0.7663 | 0.7569 | 0.1016 | 0.4531 | 0.8984     | 0.0001      | ok     |
```

### CLI options

```
--doc PATH             Run a bundled/JSON sample document
--image PATH           Page image or PDF (consumed by real engines)
--ground-truth PATH    Ground-truth .txt file
--source-text PATH     Text the mock engine 'reads' (defaults to ground truth)
--mock-judge           Force the offline judge even if DeepEval is configured
--json                 Emit JSON rows instead of a Markdown table
--list-engines         Print the engine catalog (availability) and exit
```

## Installing real engines

Each adapter is independent — install only the engines you want to benchmark
(see `requirements-engines.txt`). These are large downloads and a GPU is
strongly recommended.

```bash
# Datalab Chandra (local HuggingFace inference)
pip install "chandra-ocr[hf]"

# DeepSeek-OCR / Qwen3-VL / dots.ocr
pip install "transformers>=4.57" torch accelerate qwen-vl-utils

# Granite Docling
pip install docling
```

Once installed, `python run_eval.py --list-engines` reports them as `available`,
and `run_eval.py` / the UI automatically prefer real engines over the mocks. Pass
an image with `--image scan.png --ground-truth truth.txt` to score a real page.

## Enabling the real LLM judge (G-Eval)

The default judge is the deterministic offline `MockJudge`. To use DeepEval's
G-Eval (an LLM grades the OCR output against the ground truth on a rubric):

```bash
pip install deepeval
cp .env.example .env          # then edit .env
export OPENAI_API_KEY=sk-...  # or configure another DeepEval model provider
export OCR_JUDGE_MODEL=gpt-4o-mini
```

With a key present and `deepeval` installed, the evaluator uses G-Eval
automatically. Set `OCR_FORCE_MOCK_JUDGE=1` (or `--mock-judge`) to stay offline.
**Never commit real API keys** — `.env` is git-ignored and the example only ships
placeholders.

## Running the tests

```bash
pip install pytest
python -m pytest -q
```

The suite is fully offline (stdlib + pytest only): it covers the text metrics,
mock-engine determinism, engine availability gating, judge selection, and the
end-to-end evaluator (the more accurate engine must win; a failing engine must be
scored, not fatal).

## Notes on scoring

* **CER / WER** — character / word error rate vs. ground truth (lower is better).
* **Similarity** — `1 - editdistance/maxlen`, in `[0, 1]` (higher is better).
* **Jaccard** — token-set overlap, an order-insensitive recall proxy.
* **G-Eval** — LLM-as-a-judge correctness score in `[0, 1]`; offline stand-in
  blends similarity and token overlap.
* **Composite** — `0.6·G-Eval + 0.3·similarity + 0.1·jaccard`, used to rank.

Weights live in `ocreval/config.py` (`COMPOSITE_WEIGHTS`) — tune them for your
document mix.
