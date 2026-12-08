# PR Guardian Concepts Guide

This document explains the engineering concepts used in PR Guardian in plain language, phase by phase, with pointers to the exact files where each concept lives.

---

## Phase 0: Foundation, APIs, and the LLM Wrapper

### 1. Environment Variables and `.env` Files
**What it is:** Environment variables are key-value settings stored outside your code (for example `GEMINI_API_KEY` or `GITHUB_TOKEN`). Keeping secrets in a local `.env` file (which is listed in `.gitignore`) prevents passwords and API keys from ever being uploaded to GitHub, while `.env.example` shows other developers which variables they need to fill in.  
**Where it appears:** [`.env.example`](../.env.example), [`.gitignore`](../.gitignore), [`src/pr_guardian/config.py`](../src/pr_guardian/config.py)

### 2. Data Validation with Pydantic
**What it is:** Instead of passing around loose Python dictionaries where keys can be misspelled or missing, Pydantic lets us define typed classes (`BaseModel`) with exact field names and types. If GitHub or an LLM returns unexpected data, Pydantic catches the problem immediately with a clear error message.  
**Where it appears:** [`src/pr_guardian/models.py`](../src/pr_guardian/models.py)

### 3. Single LLM Wrapper (Provider Abstraction)
**What it is:** All calls to an AI model go through one module instead of calling the Gemini SDK directly from everywhere in the app. Because every caller talks to `LLMClient` (which uses a small `LLMProvider` interface), switching from Google Gemini to another provider later only requires adding one adapter class—none of the analysis features have to change.  
**Where it appears:** [`src/pr_guardian/llm.py`](../src/pr_guardian/llm.py)

### 4. Structured LLM Outputs
**What it is:** Normal LLM responses are free-form text, which is hard for code to parse reliably. Structured output forces the model to respond with JSON that matches a Pydantic schema (for example, specific fields like `summary` and `severity`), so downstream Python code can use the result safely.  
**Where it appears:** [`src/pr_guardian/llm.py`](../src/pr_guardian/llm.py) (`generate_structured` and `call_structured`)

### 5. Token, Latency, and Cost Logging
**What it is:** Every LLM call sends prompt tokens (`input_tokens`), receives completion tokens (`output_tokens`), and takes time (`latency_ms`). Logging these metrics on every call makes it easy to spot slow steps, estimate dollar cost, and optimize prompts later.  
**Where it appears:** [`src/pr_guardian/llm.py`](../src/pr_guardian/llm.py) (`LLMUsage`, `estimate_cost_usd`)

### 6. REST API Clients and Graceful Error Handling
**What it is:** GitHub exposes pull requests, diffs, and issues over HTTP endpoints (REST APIs). A good client handles real-world problems gracefully: pagination (when a PR changes more than 100 files), missing issue links (warning instead of crashing), 404s, and API rate limits (`403`/`429`).  
**Where it appears:** [`src/pr_guardian/github_client.py`](../src/pr_guardian/github_client.py)

### 7. Mocking in Unit Tests
**What it is:** Tests should be fast, free, and repeatable without needing internet access or real API keys. Mocking replaces real HTTP calls (`requests.Session`) and real Gemini API calls with fake responses inside tests, so we can test our parsing, error handling, and logging logic reliably in seconds.  
**Where it appears:** [`tests/test_github_client.py`](../tests/test_github_client.py), [`tests/test_llm.py`](../tests/test_llm.py)

### 8. Continuous Integration (CI) with `ruff` and `pytest`
**What it is:** CI automatically runs checks on GitHub whenever code is pushed or a pull request is opened. Here, `ruff` checks code formatting/imports/bugs statically, and `pytest` runs all unit tests so broken code is caught before merging into `main`.  
**Where it appears:** [`.github/workflows/ci.yml`](../.github/workflows/ci.yml), [`pyproject.toml`](../pyproject.toml)
