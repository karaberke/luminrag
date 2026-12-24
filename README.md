---
title: LuminRAG
emoji: 🌿
colorFrom: yellow
colorTo: green
sdk: docker
app_port: 8000
license: agpl-3.0
---

<p align="center">
  <img src="frontend/public/brand.svg" alt="LuminRAG — a book growing into a knowledge graph" width="88" height="88" />
</p>

<h1 align="center">LuminRAG</h1>

<p align="center">Ask questions about your course materials and open the page or slide behind each citation.<br>
<a href="https://luminrag.karaberke.com/"><strong>Try LuminRAG</strong></a></p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0-66834d" alt="License: AGPL-3.0" /></a>
  <a href="docs/getting-started.md"><img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white" alt="Python 3.12 or newer" /></a>
  <a href="frontend/package.json"><img src="https://img.shields.io/badge/React-19-149ECA?logo=react&logoColor=white" alt="React 19" /></a>
  <a href="docs/usage.md"><img src="https://img.shields.io/badge/storage-in_your_browser-66834d" alt="Knowledge bases stored in your browser" /></a>
</p>

<p align="center">
  <a href="#motivation">Motivation</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#contributing">Contributing</a> ·
  <a href="#documentation">Documentation</a>
</p>

![Two citations open the highlighted passages in the BERT and RoBERTa reading notes.](docs/media/citations.gif)

*This demo uses a prepared answer and sample reading notes on [BERT](https://aclanthology.org/N19-1423/) and [RoBERTa](https://arxiv.org/abs/1907.11692).*

## Motivation

“Which slide actually says that?” is the question I wanted LuminRAG to answer. A study tool is much more useful to me if I can check a claim without hunting through a week’s worth of lecture notes. Clicking a citation opens the original page, slide, or passage alongside the answer.

## Quick Start

[Open LuminRAG](https://luminrag.karaberke.com/) or follow the [local setup instructions](docs/getting-started.md) to run your own copy.

To try LuminRAG without a key, open **Explore examples** and choose a notebook on Transformers, memory or stellar collisions. Choose a prepared question, open a numbered citation to read the supporting summary, or follow its link to the original paper. **Graph** opens the same searchable topic map used for uploaded material. Example answers and their source summaries are prepared in advance.

To work with your own files, follow these steps.

1. Select **Connect AI**. Choose **Connect with OpenRouter** or enter a key for OpenRouter, OpenAI, Anthropic, or Ollama Cloud. Your provider receives relevant source material and may charge for usage.
2. Choose a PDF with selectable text, click **Upload & Ingest**, and wait for **Materials ready to ask about**.
3. Ask a question your notes can answer. For example, if you uploaded lecture 4 on linear regression, try “What assumptions does lecture 4 make about the errors?”
4. Click a numbered citation. The PDF should open to the supporting page with the relevant text highlighted.

## Usage

- **Choose a model.** Click the model name below the question box. Pick a suggestion or search **More models**. Your choice applies to the next questions in this tab. To change the default, open **AI settings → Customize models**.
- **Check an answer.** Turn on **Sources → Verify answers** to check the draft against the retrieved passages. This takes longer and uses more tokens. If the check still finds unsupported claims, LuminRAG withholds the draft. A matching PDF section or definition stays available as a link.
- **Target a source.** Try “Explain the definition on page 24 of Methods.pdf” or “How do Methods.pdf and Results.pdf measure uncertainty?” PDF page numbers count from the first page, including the cover.
- **Ask across your files.** LuminRAG picks relevant passages automatically. Ask “What does each paper say about this?” or select **Sources → Include all documents** to look for one passage per file before taking more from the same file. The answer may cite fewer files.
- **Explore the graph.** Follow a highlighted path from a topic to its supporting material. Turn on editing to connect concepts, merge duplicates, or add notes with Markdown, LaTeX, and `[[wikilinks]]`. You can undo and redo edits.
- **Move your work.** Export a `.lumin` backup before switching devices or clearing browser data. The backup includes your files, graph, and chats. You’ll reconnect your provider after importing it.

The [user guide](docs/usage.md) covers supported formats, resuming uploads, and restoring backups. You can import PDFs, images, Office files, HTML, EPUB, Markdown, and plain text.

## How it works

```mermaid
flowchart LR
    A[Your learning material] --> B[Parse and preserve sources]
    B --> C[Passage embeddings]
    B --> D[Topic → Subtopic → Content graph]
    Q[Your question] --> E[Dense / graph / hybrid retrieval]
    C --> E
    D --> E
    E --> F[Answer with source citations]
    E --> G[Verify answers]
    G --> F
    F --> H[Read the evidence and explore the graph]
```

The frontend uses React, TypeScript, Sigma and IndexedDB. The Python service uses FastAPI, FastEmbed, NumPy and NetworkX. See the [architecture](code_logic.md) and [API reference](docs/reference.md) for details.

## Your data and keys

- **Browser storage:** Knowledge bases, original files and chats live in IndexedDB. Export backups before clearing browser data.
- **Temporary hosted compute:** The service parses material, builds embeddings and runs retrieval in isolated temporary workspaces. It can restore compute state from your browser when its cache expires.
- **Your provider:** Prompts and relevant source context go to the AI provider you select. Use HTTPS for remote deployments.
- **Key handling:** Provider keys are held in the current tab's memory and temporarily in server memory while processing requests. They are sent over HTTPS and never written to browser storage, server storage, logs or workspace backups. Closing the tab clears its copy.
- **Local files:** Actual `.env` files, credential files, local datasets and agent instructions are excluded from Git. The committed `.env.example` templates contain no keys.

Read the [security policy](SECURITY.md) and [deployment guide](docs/deployment.md) before exposing a service publicly.

## Current boundaries

Standard PDF ingestion requires selectable text. Scanned pages need the visual slide option with a vision-capable provider or external OCR. Hosted audio/video is not supported. Word previews can paginate differently from Microsoft Word. Browser storage can be cleared or evicted, so keep exported backups. Application login and optional Drive sync are future work.

## Contributing

Fork the repository, clone your fork, and create a branch for one focused change. Replace `YOUR_USERNAME` with your GitHub username.

```sh
git clone https://github.com/YOUR_USERNAME/luminrag.git
cd luminrag
git switch -c my-change
```

For local development, start with Python 3.12, Node.js 24, and pnpm 10. Node.js 22 also works from 22.13 onward. Follow the [macOS and Linux instructions](docs/getting-started.md#macos-and-linux) or expand the Windows steps below.

<details>
<summary>Windows setup and launch (PowerShell)</summary>

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip --isolated install --index-url https://pypi.org/simple --require-hashes --only-binary=:all: -r requirements-bootstrap.lock
.venv/Scripts/python.exe -m pip --isolated install --index-url https://pypi.org/simple --require-hashes --only-binary=:all: -r requirements-hosted.lock
.venv/Scripts/python.exe -m pip check
pnpm --dir frontend install --frozen-lockfile
.\scripts\run_local.ps1
```

Open http://127.0.0.1:5173. The first startup downloads and verifies the retrieval models. The launcher starts both services in temporary-workspace mode. Use `-SelfHosted` for persistent local storage.

</details>

Run the frontend checks from the repository root.

```sh
pnpm --dir frontend lint
pnpm --dir frontend build
```

To test a citation by hand, upload a sample PDF, ask a question, and check that the citation opens the right page. The Python and frontend regression suites are maintained separately from the public checkout. If you’re changing the optional Rust code, run the included tests with the Rust 1.91.1 toolchain installed through rustup. The [native setup guide](docs/getting-started.md#native-acceleration) covers the linker and toolchain.

```sh
cargo +1.91.1 test --locked --offline --manifest-path native/Cargo.toml
```

Open a pull request against `main` describing what changed and which checks you ran. Keep API keys, private documents, and workspace exports out of commits. See the [contribution guide](CONTRIBUTING.md) for more ways to help.

## Public Docker deployment

Copy `.env.example` to `.env`, set your hostname
and the token of a dedicated Cloudflare Tunnel, then run
`docker compose up -d --build --wait --wait-timeout 300`.
The [deployment guide](docs/deployment.md) covers the one-time dashboard route.
Docker supplies Python and Node.

## Documentation

| I want to… | Start here |
| --- | --- |
| Run locally or with Docker | [Getting started](docs/getting-started.md) |
| Upload, ask questions, edit graphs or restore a backup | [User guide](docs/usage.md) |
| Deploy the frontend and Python service | [Deployment guide](docs/deployment.md) |
| Configure limits or call the API | [Configuration and API](docs/reference.md) |
| Understand the data and reasoning pipeline | [Architecture](code_logic.md) |
| Run checks or contribute a change | [Contributing](CONTRIBUTING.md) |

## License

Created and maintained by [Berke Kara](https://github.com/karaberke). Licensed under [AGPL-3.0](LICENSE). Operators of modified network-accessible versions must provide the corresponding source as required by the license.
