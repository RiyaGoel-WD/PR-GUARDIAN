# PR Guardian

**Intelligent Software Quality and Developer Assistance Platform**

PR Guardian analyzes GitHub pull requests beyond surface-level style checks. It checks whether code changes satisfy the linked issue, maps affected callers across the codebase, estimates regression risk, recommends missing tests, investigates flaky CI failures, and helps new contributors understand unfamiliar repositories—bringing everything together into one Pull Request Intelligence Report.

> **Core rule:** PR Guardian never presents an uncertain prediction as a confirmed bug. Every finding carries evidence and a confidence label (`Verified`, `Potential risk`, or `Suggestion`).

## Who It Is For

- **Maintainers & Reviewers** who want fast, context-aware PR reviews with clear evidence and regression risk scores.
- **Developers & Contributors** who want to understand unfamiliar repositories, check requirement coverage, and catch edge-case bugs before merging.

## Current Status

This project is being built phase-by-phase following [docs/PR_Guardian_Project_Spec.pdf](docs/PR_Guardian_Project_Spec.pdf):
- **Phase 0 (current):** Repository setup, CI (`ruff` + `pytest`), GitHub PR & issue fetcher, and a single swappable LLM wrapper (`Gemini`) with structured output and token/latency/cost logging.

## Local Setup

1. **Create and activate a virtual environment** (Python 3.11+):
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```

2. **Install the package and dev tools:**
   ```bash
   pip install -e ".[dev]"
   ```

3. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set your `GEMINI_API_KEY` and `GITHUB_TOKEN`. Never commit `.env`.

4. **Run linting and tests:**
   ```bash
   ruff check .
   pytest
   ```
