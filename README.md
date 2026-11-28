<div align="center">

# 🧪 AI-TEST-KIT

### AI Agent & RAG Eval Framework

**Production-grade evaluation and functional testing for LLM apps, RAG pipelines, and single- & multi-agent systems.**

Define suites in YAML or code · Plug in any target · Score with deterministic + LLM-as-a-Judge metrics · Gate releases in CI/CD

<br/>

[![Python](https://img.shields.io/badge/Python-3.13%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge)](LICENSE)
[![Offline First](https://img.shields.io/badge/Runs-Offline%20by%20default-8b5cf6?style=for-the-badge)](#-quickstart)
[![CI Ready](https://img.shields.io/badge/CI%2FCD-Quality%20Gates-f97316?style=for-the-badge&logo=githubactions&logoColor=white)](#-quality-gates--exit-codes)
[![pytest](https://img.shields.io/badge/pytest-plugin-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)](#-pytest-integration)

[**Quickstart**](#-quickstart) ·
[**Features**](#-features) ·
[**Architecture**](#-architecture) ·
[**Suite Anatomy**](#-anatomy-of-a-suite) ·
[**CLI**](#-cli-reference) ·
[**Docs**](#-documentation) ·
[**CI**](#-cicd-integration)

</div>

---

## ✨ Why aitestkit?

Evaluating LLM systems with ad-hoc scripts doesn't scale. **aitestkit** gives you a repeatable, auditable way to test the whole stack, from a single prompt to a multi-agent workflow, and turn the results into a hard pass/fail signal for your release pipeline.

| | |
|---|---|
| 🔌 **Pluggable targets** | Test Python functions, HTTP APIs, shell commands, LangGraph apps, MCP servers, or your own custom adapter |
| 📏 **Deterministic + LLM-judged metrics** | Exact/regex/JSON-schema checks alongside faithfulness, groundedness, and custom-rubric judges |
| 🧠 **Beyond single-turn** | Multi-turn memory, tool-call trajectories, handoffs, loop detection, plan validity |
| 🚦 **Release quality gates** | Min pass-rate, flaky limits, per-metric thresholds, regression-vs-baseline, and cost caps |
| 🔒 **Offline & secret-free CI** | Built-in `fake` provider plus record/replay cassettes, so PR pipelines need zero API keys |
| 📊 **Rich evidence** | Crash-safe JSONL, JUnit XML, single-file HTML report with trajectories, cost, latency, and token breakdowns |

---

## 🚀 Quickstart

> Everything below runs **offline**. The `fake` provider and deterministic metrics need no API keys.

### 1. Install

```bash
pip install aitestkit                    # core (offline-capable)
```

<details>
<summary><b>📦 Optional extras</b></summary>

```bash
pip install "aitestkit[anthropic]"       # provider extras
pip install "aitestkit[chroma]"          # vector DB extras
pip install "aitestkit[deepeval,ragas]"  # external metric backends
pip install "aitestkit[otel]"            # OpenTelemetry export
```

</details>

<details>
<summary><b>🛠️ Install from source (with uv)</b></summary>

```bash
git clone https://github.com/VenkateshDoijode/AI-Agent-RAG-Eval-Framework.git
cd AI-Agent-RAG-Eval-Framework
uv sync
```

</details>

> **Requires Python 3.13+**

### 2. Run the bundled demo suites

```bash
cd examples

PYTHONPATH=. aitestkit run suites/llm/llm_suite.yaml                      # LLM app
PYTHONPATH=. aitestkit run suites/rag/rag_suite.yaml                      # RAG pipeline
PYTHONPATH=. aitestkit run suites/agent/agentic_suite.yaml                # Agents
PYTHONPATH=. aitestkit run suites/memory/memory_suite.yaml                # Memory
PYTHONPATH=. aitestkit run suites/a_b_testing/prompt_matrix_suite.yaml    # A/B prompts
```

### 3. Compare chunking strategies on a golden set

```bash
PYTHONPATH=. aitestkit chunk-compare \
    dataset_testcases/corpus dataset_testcases/golden/retrieval.yaml \
    --strategies fixed,hierarchical --embedder fake:fake
```

---

## 🧩 Features

### What you can test

| Area | Coverage |
|---|---|
| 💬 **LLM apps** | exact / regex / JSON-schema / contains · latency · cost · LLM-judge correctness + custom rubrics (self-consistency sampling, judge==SUT bias warning, pairwise position-swap) |
| 📚 **RAG** | recall@k · precision@k · MRR · nDCG · hit-rate · rerank delta · faithfulness (claim decomposition → per-claim verification) · groundedness · answer relevancy · contextual precision/recall · citation accuracy · context-window budgets · multi-turn coherence · stage attribution (ingestion / retrieval / generation) |
| 📥 **Ingestion** | parsing · metadata completeness · dedup checks |
| 🤖 **Agents** | tool sequence/args/preconditions · forbidden tools · confirmation requirements · handoffs · loop detection · termination · task completion · reasoning coherence · plan validity · trajectory diff vs golden |
| 🧠 **Memory** | multi-turn sessions · direct `MemoryStore` inspection · context retention · contradiction resolution · forgetting · restart persistence |
| 🗄️ **Vector DBs** | index count · embedding drift (re-embed sample, cosine shift) on Chroma / FAISS / pgvector / Qdrant / Pinecone |
| 🧹 **Data quality** | column expectations (`not_null` / `unique` / `regex` / `range` / `set` / PII) + Great Expectations bridge |
| 🔗 **External backends** | any [deepeval](https://github.com/confident-ai/deepeval) or [ragas](https://github.com/explodinggradients/ragas) metric via adapter metrics |

### Supported target types

```yaml
target:
  type: python     # python | http | command | langgraph | mcp | custom
```

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[📄 YAML / Code<br/>Test Suites] --> B[⚙️ Runner]
    D[(📚 Datasets<br/>cases + conversations)] --> B
    B --> C[🔌 Target Adapter<br/>python · http · command<br/>langgraph · mcp · custom]
    C --> E[🤖 App Under Test<br/>LLM · RAG · Agents]
    E --> F[📏 Metrics Engine]
    F --> G1[Deterministic<br/>metrics]
    F --> G2[LLM-as-a-Judge<br/>metrics]
    G1 --> H[🚦 Quality Gates]
    G2 --> H
    H --> I[📊 Reports<br/>JSONL · JSON · JUnit · HTML]
    H --> J{{✅ / ❌ CI Exit Code}}
```

---

## 📐 Anatomy of a suite

A suite is a single YAML file describing the target, datasets, metrics, and release gates.

<details open>
<summary><b>📄 <code>suite.yaml</code></b></summary>

```yaml
name: my-suite
target:                        # the app under test
  type: python                 # python | http | command | langgraph
  function: "myapp.chat:run"

datasets:
  - cases.yaml                 # cases + conversations

judge:                         # LLM-as-judge provider (only if judge metrics used)
  provider: openai
  model: gpt-4o-mini
  self_consistency: 1          # k-sample judge scoring (bias control)

embedder:
  provider: openai
  model: text-embedding-3-small

models:                        # SUT matrix: each case runs per provider:model
  - openai:gpt-4o-mini
  - anthropic:claude-sonnet-4-5

prompts:                       # prompt matrix: each case runs per variant
  - name: terse
    template: "Answer in one word: {input}"

providers:                     # per-provider tuning
  openai: {rpm: 500, api_key_env: OPENAI_API_KEY}

memory:                        # inspectable MemoryStore for memory metrics
  store: "myapp.memory:store"

vectordb:                      # vector store under test
  type: chroma
  collection: docs

tools:                         # tool registry with fault injection + mocks
  search: {function: "myapp.tools:search", fault: {times: 1, error: "timeout"}}

metrics:
  - name: faithfulness
    threshold: 0.85
  - name: recall_at_k
    k: 5
  - name: tool_sequence

repeat: 3                      # pass/fail variance -> flaky status
concurrency: 8
case_timeout_seconds: 300
max_cost_usd: 0.50             # run-level budget cap

gates:                         # quality gates (exit code 5 on failure)
  min_pass_rate: 0.9
  max_error_cases: 0
  max_flaky: 0.2               # fraction of cases allowed flaky
  max_skip_rate: 0.0           # fraction of metric results allowed skipped
  per_metric:
    faithfulness: {min_mean: 0.85}
  max_regression_vs_baseline: 0.02

coverage:                      # requirement coverage by tag
  tools: agentic-tools
  memory: memory
```

</details>

<details open>
<summary><b>🧾 <code>cases.yaml</code></b></summary>

```yaml
cases:
  - id: refund-policy
    input: "can I get a refund?"
    expected_output: "refunds within 30 days"
    context: ["Refund policy: full refund within 30 days of purchase."]
    expected_retrieval_ids: ["policy:0"]
    expected_tools: [{name: get_balance, args: {account: checking}}]
    tags: [rag, policy]

conversations:
  - id: remember-name
    session_id: s1
    turns:
      - input: "my name is ada"
      - input: "what is my name"
    metadata: {must_remember: ["ada"]}
```

</details>

---

## 🖥️ CLI reference

```bash
aitestkit run suite.yaml [--out DIR] [--report console,json,junit,html]
    [--judge anthropic --judge-model claude-sonnet-4-5]
    [--baseline-save TAG] [--baseline FILE]
    [--cassette FILE --cassette-mode record|replay]
    [--resume results.jsonl]
    [--export otel,allure] [--otel-endpoint URL]
    [--allow-command-targets] [--no-allow-python-targets]

aitestkit report results.json --out DIR --report json,junit,html
aitestkit compare baseline.json results.json
aitestkit trends                          # metric drift over history
aitestkit chunk-compare corpus/ golden.yaml --strategies fixed,semantic
aitestkit doctor [suite.yaml]             # env/deps diagnostics
aitestkit init                            # scaffold a suite
```

---

## 🚦 Quality gates & exit codes

| Code | Meaning |
|:---:|---|
| `0` | ✅ All cases passed, gates met |
| `1` | ❌ Test failures or gate violations |
| `2` | ⚠️ Configuration error (bad suite, missing keys) |
| `3` | 💸 Budget cap hit mid-run |
| `5` | 🚧 Quality gate failed |

### Result statuses

Cases end as one of:

| Status | Meaning |
|---|---|
| ✅ `passed` | All metrics met their thresholds |
| ❌ `failed` | One or more metrics fell below threshold |
| 💥 `error` | Provider timeouts / infra failures, **never** counted as quality failures |
| ⏭️ `skipped` | Required fields missing |
| 🎲 `flaky` | Mixed outcomes across `repeat` runs |

Metric results carry `scored | error | skipped` plus a `details` evidence payload: judge rationale, unsupported claims, tool diffs, and trajectory diffs.

### 📊 Run artifacts

Every run writes:

- `results.jsonl`: incremental and crash-safe (`--resume` continues a run)
- `results.json`
- `junit.xml`
- `aitestkit-report.html`: single-file report with per-case detail, metric scores, collapsible trajectories, and cost/latency/token breakdowns split into **judge vs SUT**

> 🔐 All persisted output is **redacted by default** (`--no-redact` to disable).

---

## 🧪 pytest integration

Files named `*.aitestkit.yaml` are collected as tests automatically (the plugin registers via entry point):

```bash
pytest
```

Or write imperative checks in code:

```python
from aitestkit import TestCase, assert_test
from aitestkit.metrics.deterministic import Contains
from aitestkit.targets.python_target import PythonTarget

async def test_greeting():
    output = await PythonTarget(spec="myapp:chat").invoke(TestCase(input="hi"))
    await assert_test(TestCase(input="hi"), output, [Contains(substrings=["hello"])])
```

---

## 🔁 CI/CD integration

`results.jsonl`, `junit.xml`, and `aitestkit-report.html` are designed as CI artifacts.

- ✅ `$GITHUB_STEP_SUMMARY` and `::error` annotations are emitted automatically on GitHub Actions
- 🦊 A ready-to-use GitLab pipeline is included (`.gitlab-ci.yml`)
- 🌙 Nightly live-provider runs can replay a small smoke suite with `--max-cost-usd` as a spend cap
- 🔒 PR pipelines can run with **zero secrets** using cassettes (`--cassette-mode replay`)

<details>
<summary><b>Example GitHub Actions job</b></summary>

```yaml
name: llm-quality-gate
on: [pull_request]

jobs:
  eval:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.13"
      - run: pip install aitestkit
      - run: aitestkit run suites/rag/rag_suite.yaml --cassette cassettes/rag.json --cassette-mode replay --report junit,html
      - uses: actions/upload-artifact@v4
        if: always()
        with:
          name: aitestkit-report
          path: |
            aitestkit-report.html
            junit.xml
            results.json
```

</details>

---

## 📚 Documentation

Standalone guides live under [`docs/`](docs/). Each covers **config → run → validating `results.json`**.

| Guide | Covers |
|---|---|
| [`getting-started.md`](docs/getting-started.md) | install, suite anatomy, metrics list, CLI flags |
| [`harness-overview.md`](docs/harness-overview.md) | trajectory replay, tool mocks/faults, prompt sim |
| [`response-testing.md`](docs/response-testing.md) | output metrics (exact/contains/regex/json/latency) + judge |
| [`schema-testing.md`](docs/schema-testing.md) | `json_schema` + `data_quality` expectations |
| [`prompt-testing.md`](docs/prompt-testing.md) | prompt variants, `prompt_sim`, injection/adversarial probes |
| [`llm-testing.md`](docs/llm-testing.md) | model/prompt matrices, cassettes, baselines, judges |
| [`ab-testing.md`](docs/ab-testing.md) | prompt/model variant matrices, pairwise judge |
| [`judge-testing.md`](docs/judge-testing.md) | LLM judge: providers, self-consistency, bias guards |
| [`python-assertions.md`](docs/python-assertions.md) | `assertions/` package, imperative `.py` checks for pytest |
| [`rag-testing.md`](docs/rag-testing.md) | retrieval + generation + ingestion metrics, chunk-compare |
| [`vectordb-testing.md`](docs/vectordb-testing.md) | index integrity, embedding drift, retrieval consistency |
| [`agent-testing.md`](docs/agent-testing.md) | trajectories, tool calls, guardrails, handoffs |
| [`memory-testing.md`](docs/memory-testing.md) | multi-turn conversations, MemoryStore inspection |
| [`api-testing.md`](docs/api-testing.md) | REST endpoints via `type: http` |
| [`mcp-testing.md`](docs/mcp-testing.md) | MCP servers via `type: mcp` |
| [`reliability-testing.md`](docs/reliability-testing.md) | flaky detection, fault injection, baselines, drift |
| [`regression-testing.md`](docs/regression-testing.md) | behavioral drift across model/prompt/KB versions |
| [`banking-testing.md`](docs/banking-testing.md) | worked example: funds-transfer agent end-to-end |
| [`custom-adapters.md`](docs/custom-adapters.md) | custom providers + `type: custom` target adapters |
| [`ci-cd.md`](docs/ci-cd.md) | GitLab pipeline, artifacts, release process |

---

## 🧠 Design notes

- 🧬 **Versioned result schema** (`schema_version`): baselines, cassettes, and trajectories migrate instead of silently breaking.
- 💰 **Cost attribution**: judge calls are attributed to metrics, and `CaseResult` splits `judge_usage` vs `sut_usage` so costs never blur.
- 🛡️ **Locked-down by default options**: `command:` targets run argv without a shell and require `--allow-command-targets`; `python:` targets can be disabled with `--no-allow-python-targets` in locked-down CI.
- 💤 **Lazy provider imports**: missing extras produce a helpful `pip install 'aitestkit[extra]'` hint, not an `ImportError`.
- 📼 **Cassettes**: record/replay provider traffic (sanitized at write time) so PR CI needs zero secrets.

---

## 🗂️ Repository layout

```text
.
├── src/aitestkit/      # framework source
├── assertions/         # imperative Python assertions
├── suites/             # YAML test suites
├── dataset_testcases/  # golden sets & corpora
├── cassettes/          # recorded provider traffic
├── prompts/            # prompt templates / variants
├── evidence/           # run evidence & artifacts
├── ci/                 # CI helpers
├── docs/               # guides
├── tests/              # framework's own tests
├── .gitlab-ci.yml
├── pyproject.toml
└── CHANGELOG.md
```

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

1. Fork the repo
2. Create a feature branch: `git checkout -b feat/amazing-metric`
3. Commit your changes: `git commit -m "feat: add amazing metric"`
4. Push and open a Pull Request

Please see [`AGENTS.md`](AGENTS.md) for repository conventions and [`CHANGELOG.md`](CHANGELOG.md) for release history.

---

## 📄 License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for details.

---

<div align="center">

**Built by [Venkatesh Doijode](https://github.com/VenkateshDoijode)**

Also check out 👉 [**LLM-Strata**](https://github.com/VenkateshDoijode/LLM-Strata): an end-to-end framework for testing the security, safety, and robustness of LLM/AI applications.

⭐ If this project helps you ship more reliable AI, consider giving it a star!

</div>
