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

---

## Phase 1: Diff Parsing, Chunking, Findings, and Reports

### 9. Unified Diffs and Hunks
**What it is:** Git represents code changes as a unified diff: each changed file has `@@ -old_start,old_count +new_start,new_count @@` headers ("hunks") followed by lines starting with `-` (removed), `+` (added), or a space (unchanged context). Parsing these headers in plain Python lets us track exact line numbers without relying on the AI to guess them.  
**Where it appears:** [`src/pr_guardian/diff_utils.py`](../src/pr_guardian/diff_utils.py) (`parse_unified_diff`, `DiffHunk`)

### 10. Big-Diff Chunking
**What it is:** Large pull requests can exceed an LLM's context window or cost budget if sent all at once. Chunking packs small hunks from the same file together up to a character limit (`max_chars_per_chunk`), and splits extra-large hunks along line boundaries while repeating the file and hunk header so each slice stays understandable.  
**Where it appears:** [`src/pr_guardian/diff_utils.py`](../src/pr_guardian/diff_utils.py) (`chunk_diff`, `DiffChunk`)

### 11. Evidence-First Findings and Confidence Labels
**What it is:** Every issue reported by PR Guardian uses the `Finding` schema with exact file/line ranges, concrete `evidence`, and one of three labels: `Verified` (proven by a tool, call graph, or test), `Potential risk` (inferred from evidence), or `Suggestion` (advice). Because reading a diff alone cannot prove a bug without running code or tools, `review_diff` automatically downgrades any LLM-claimed `"verified"` label to `"potential"`.  
**Where it appears:** [`src/pr_guardian/models.py`](../src/pr_guardian/models.py) (`Finding`), [`src/pr_guardian/analysis/review.py`](../src/pr_guardian/analysis/review.py)

### 12. Markdown Reporting and PR Comments
**What it is:** Structured `Finding` objects are easy for Python to process, while Markdown turns them into a clean, readable report with summary counts, warnings, and evidence blocks—ready to print in the terminal or post directly to a GitHub pull request via the REST API.  
**Where it appears:** [`src/pr_guardian/report/render.py`](../src/pr_guardian/report/render.py), [`src/pr_guardian/github_client.py`](../src/pr_guardian/github_client.py) (`post_pr_comment`), [`src/pr_guardian/cli.py`](../src/pr_guardian/cli.py)

---

## Phase 2: AST Parsing, Embeddings, Chroma, and RAG

### 13. Abstract Syntax Tree (AST) Parsing
**What it is:** Instead of treating Python files as plain text, Python's built-in `ast` module parses source code into a tree of functions, classes, methods, docstrings, and line numbers. Using an AST lets us cut code cleanly at function boundaries and catch `SyntaxError` files without crashing. We also hide the parser behind a `LanguageParser` interface so `tree-sitter` can be added for other languages later.  
**Where it appears:** [`src/pr_guardian/indexing/parser.py`](../src/pr_guardian/indexing/parser.py)

### 14. AST Code Chunking and Docs Indexing
**What it is:** Splitting code by AST symbols (`CodeChunk`) and documentation by Markdown headings (`DocChunk`) keeps related logic and context together, rather than slicing arbitrarily every 50 lines. Each chunk stores metadata (`file_path`, `line_start`, `line_end`, `symbol_name` or `section`, and a `file_hash`) so answers can point back to exact lines.  
**Where it appears:** [`src/pr_guardian/indexing/chunker.py`](../src/pr_guardian/indexing/chunker.py), [`src/pr_guardian/indexing/docs_index.py`](../src/pr_guardian/indexing/docs_index.py)

### 15. Embeddings and Vector Databases (Chroma)
**What it is:** An embedding turns a piece of text (like a function or README section) into a list of numbers (`float` vector) where similar meanings sit close together. Chroma stores those vectors alongside metadata across three collections (`code_chunks`, `docs`, and `issues`) so we can search a large repo by meaning in milliseconds.  
**Where it appears:** [`src/pr_guardian/indexing/embeddings.py`](../src/pr_guardian/indexing/embeddings.py), [`src/pr_guardian/indexing/store.py`](../src/pr_guardian/indexing/store.py)

### 16. RAG (Retrieval-Augmented Generation) with Citations
**What it is:** Instead of stuffing an entire repository into an LLM prompt, RAG first retrieves the top matching code and doc chunks from Chroma for the user's question, passes only those snippets plus the repo tree to the LLM, and returns an answer backed by `file:line` and doc-section citations (`explain-repo`).  
**Where it appears:** [`src/pr_guardian/analysis/contributor.py`](../src/pr_guardian/analysis/contributor.py), [`src/pr_guardian/cli.py`](../src/pr_guardian/cli.py) (`explain-repo`)
