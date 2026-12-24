[← Back to LuminRAG](../README.md)

# Configuration and API

| Variable | Purpose |
|---|---|
| `LUMIN_HOSTED=1` | Temporary isolated workspaces, per-request BYOK, no environment provider keys or A/V |
| `ALLOWED_ORIGINS` | Exact allowed frontend origins, comma-separated; wildcard is rejected |
| `HOST`, `PORT` | Listener address/port; hosted defaults 0.0.0.0:8000 |
| `LUMIN_MAX_WORKSPACES` | Bounded workspace cache; default8 |
| `LUMIN_MAX_WORKSPACE_BYTES` | Temporary workspace disk budget in bytes. Hosted Compose defaults to 128 MiB, standalone hosted mode to 256 MiB. |
| `FASTEMBED_CACHE_PATH` | Shared ONNX model cache; baked into the hosted image |
| `LUMIN_MODEL_THREADS` | ONNX threads per model; default2 |
| `LUMINRAG_INGEST_LLM_WORKERS` | Graph-extraction provider I/O ceiling; default8, hard maximum8; independent of CPU threads |
| `LUMINRAG_MAX_UPLOAD_BYTES` | Per-file byte limit. Hosted defaults to 50 MiB (52428800 bytes) and supports an explicit limit up to 128 MiB for resumable uploads. Self-hosted defaults to 64 MiB. |
| `LUMINRAG_MAX_CONCURRENT_INFERENCE` | Process-wide answer-generation admission bound |
| `FORWARDED_ALLOW_IPS` | Optional exact trusted proxy IPs/CIDRs for client-IP limits; never set blindly to `*` |
| `LUMINRAG_API_TOKEN` | Remote self-host access only |
| `LUMINRAG_ENABLE_DOCS=1` | Explicitly enable API documentation, otherwise disabled in hosted/token-protected mode |
| `LUMINRAG_DATA_DIR` | Persistent self-host data directory only |

## API and implementation

`backend/utils/` and `frontend/src/utils/` contain shared helpers. See [architecture](../code_logic.md) for data flow and [contributing](../CONTRIBUTING.md) for development guidelines.

The central compute transport is backend/llm.py. FastEmbed supplies bge-small-en-v1.5 passages/query embeddings and the MiniLM ONNX cross-encoder reranker. Dense retrieval reranks its vector candidates. Graph retrieval searches graph nodes and expands connected concepts; hybrid combines graph and dense evidence. Both answer from retrieved source passages. The UI highlights the returned graph nodes. NumPy performs exact cosine search; NetworkX stores a directed multigraph, with one canonical edge per unordered semantic pair. PowerPoint uses its native slide structure. MarkItDown converts the remaining supported Office, HTML and EPUB streams. The frontend uses React19, Sigma4, React Sigma6, Graphology, Dexie, fflate, Zustand and zundo.

The default embedding model is `BAAI/bge-small-en-v1.5`. To use the local English E5 encoder, set `vector_retriever.model` to `intfloat/e5-small-v2` in `config/llm.yaml` and rebuild the backend image. In the self-hosted Compose profile, run `docker compose --env-file .env.selfhost -f docker-compose.selfhost.yml up -d --build backend`. The build caches the selected weights. On first startup after a model switch, a self-hosted installation re-encodes the stored passages. When the old index is valid and matches the stored chunk IDs, the app saves the new vectors and reuses them on later restarts. [Lecture and public benchmark results](public-rag-benchmarks.md)

Answer generation returns Markdown and supporting quotes in the same provider call. Each quote is checked against its numbered source passage before it can become a highlight. Invalid or missing quotes fall back to the source passage. PDF page offsets and slide metadata carry the location through retrieval, saved chat and document previews. React-PDF/PDF.js and docx-preview render originals lazily on the device. Word previews use a script-disabled frame, restricted resource policy and bounded archive validation.

### Finding a passage across papers

Hosted ingestion rejects PDFs longer than 500 pages. Search can find a passage on any indexed page. The default graph pass collects up to 80 passages, alternating among equally specific concepts. With PDFs and an index available, automatic graph questions also search the text. A uniquely named paper can use a scoped text search. Choosing Graph manually keeps retrieval within the graph.

The text search combines vector similarity with local SQLite BM25 matches using reciprocal rank fusion. By default the text search passes up to twelve candidates to the reranker for automatic PDF searches and five for ordinary text. A matching section heading can reserve one of those places. The heading stays separate from quoted text and its offsets. Set `vector_retriever.pdf_keyword_search` to `false` to disable BM25. The disposable keyword index falls back to vector search when SQLite lacks FTS5 or the 64 MiB indexing limit is exceeded.

Automatic search is the default. **Sources → Include all documents** asks for evidence from each file. Remove the **All documents** label above the question box to return to automatic selection. **Sources → Advanced** contains the search method, minimum relevance and passage limit. When **Include all documents** is off, **Passage ranking** also lets you adjust how matches are ordered.

The API accepts `pdf_ranking` on each query. Ranking applies after the minimum relevance filter and before the passage cap.

| Choice | Value | Selection |
| --- | --- | --- |
| Automatic | `auto` | Looks up numbered PDF sections, searches for definitions within leading papers, balances close matches and prioritizes distinct documents for comparisons. Questions like “What does each paper say?” and “Search all my PDFs for the definition” request coverage of every document. |
| Relevance | `relevance` | Uses the reranker’s score order even if the same document appears repeatedly. |
| Balanced | `balanced` | Keeps the leader and lets a new PDF pass a repeated one when the scores differ by at most 0.02. |
| All documents | `all` | Looks for one passage from each document before filling spare slots. A search with a vector index can include files that lack graph links. |

All documents uses the multi-document budget and shows how many files contributed text. It searches the ranked index and takes up to `graph_retriever.max_chunks` candidates from that branch before merging with any graph results. A relevance threshold, an explicit passage cap, graph-only retrieval or limited space can leave documents out. Each new document needs space for at least 100 characters of its first passage, or the full passage if shorter. Short collections that fit can contribute every retrieved passage.

The concept list renders equations. When the interactive renderer cannot load, the explorer draws a simpler map of the current page. **View in source** opens the cited PDF page with the saved passage collapsed when the original is available. Repeated or ambiguous quotes retain the reported page range unless the surrounding passage resolves the location.

**Sources → Verify answers** switches the API from `fast` (default) to `thorough`.
Fast answers carry `verification_status: skipped`. Failed verification calls carry
`unavailable`. Neither displays positive verification badges. Thorough mode
withholds an answer when its source check reports unsupported factual claims.
For a matching PDF definition or numbered section, Thorough can request one
shorter revision and verify it again against the same evidence. This can add
two provider requests when the first source check fails. Fast skips this retry.
When a draft is withheld, the matching passage is still linked for inspection.
An AI review can still miss errors. Exact quote matching only verifies the location of a quote.

Automatic PDF search checks the indexed vocabulary for unambiguous adjacent
letter swaps in long words. The original question and quoted passages stay intact.
For explanations, a second local search can bring a formal definition and the
passage that gives its context into the answer together. An explicit relevance
threshold still filters both passages before any promotion.

The ordinary passage budget starts at 4,000 characters. With three or more
PDF-only results, automatic ranking can use up to 16,000 characters
(`generator.auto_pdf_max_context_chars`). Set `generator.max_context_chars` to
use a fixed ordinary budget. Explicit comparisons and all-document searches
use a separate 12,000-character budget (`generator.multi_document_max_context_chars`).
Answer verification uses the same numbered passages as generation. More text
can increase token use. The extra PDF searches run locally.

`graph_extraction` in `config/llm.yaml` defaults to compact model-based extraction for documents outside the PowerPoint outline path:
up to 64 same-source passages and 32,000 source characters per request, with
topics, subtopics and concise concept cards produced together. The original
retrieval passages and page/slide references stay unchanged. A slide and its
speaker notes form one extraction view, retaining every original passage ID.
If the model reaches its output limit, a section with multiple views splits
once at a view boundary. Only those two halves need new extraction calls.
Every view needs an explicit evidence or no-content classification. Every card
requires a primary source; unrecognized extra references are discarded only
when valid independent backing still covers the view. Uncovered material,
incomplete output and invalid primary references fail before publication.
Compact cards omit repeated quotations and keyword lists; answers still return
quotes checked against the full original passages.
`mode: combined` retains the smaller eight-passage extraction path, and
`mode: separate` retains the earlier per-passage stages.

Private local Ollama uses `local_mode: combined` by default, keeping extraction
requests within eight passages, 6,000 source characters and four workers. This selects the
existing smaller extraction path without changing the provider or model.
To opt into larger requests, set `local_mode: compact` and configure at least
a 32K context on the Ollama server, for example with
`OLLAMA_CONTEXT_LENGTH=32768` or a model created from a Modelfile containing
`PARAMETER num_ctx 32768`. Confirm the allocated context with `ollama ps` and
allow additional room for unusually token-dense sources. Larger contexts need
more memory. Ollama's OpenAI-compatible API cannot set `num_ctx` per request.
See the official [context guide](https://docs.ollama.com/context-length) and
[model configuration instructions](https://docs.ollama.com/api/openai-compatibility#setting-the-local-context-size).
Remote Anthropic, OpenAI, OpenRouter and Ollama Cloud keep compact extraction.

Source indexing overlaps provider requests. Extraction and connection
verification use at most eight concurrent provider requests by default, while
native embedding work remains serialized in bounded batches. Connection checks
retain their existing candidate and evidence limits. Valid graph search vectors
survive candidate/publication cloning, so the first question does not rebuild
the same node embeddings. Publication of passages, graph and vectors remains
atomic; no unfinished graph is presented as complete. Processing time depends
on document size, CPU availability, provider latency and server queueing.

### Fast answers and calculations

In an indexed workspace, Fast mode with automatic routing answers standalone arithmetic locally. For example, `What is 11/5?` returns `2.2` without a provider request. It supports exact rational arithmetic, bounded integer powers and exact square roots. Questions about lecture data, specified source limits and explicit retrieval modes use the normal course reader. For multiple-choice and multipart exercises, Fast mode uses local passage search when the routing rules would otherwise ask the model to choose a retrieval mode. Explicit graph, relationship and multi-document requests keep their existing routes.

Open a cited source to inspect its verified quotes. When an answer quotes several excerpts from the same passage, the source viewer lets you select each excerpt and its location. A matching quote establishes where the wording appears. Whether it supports the answer depends on the meaning of the passage.

### PowerPoint lectures

For a PowerPoint-only workspace, `vector_retriever.presentation_keyword_search: true` enables an optional combination of SQLite keyword and vector search with the standard five-candidate reranker. The default is `false`. Explicit figure, table and slide lookups follow the regular search path. The optional keyword index is built locally on first use.

Set `vector_retriever.presentation_figure_keyword_search: true` to use the same local keyword index for figure questions. New PowerPoint imports store positions for unrotated pictures and short printed labels with explicit slide coordinates. When a question names a caption above or below a pair of adjacent pictures, the reader can inspect those two panels and link each observation to its original passage. Ambiguous layouts use the ranked previews. Existing imports still supply their original previews. Reimport a deck to add its layout information.

PowerPoint ingestion reads editable text, tables, native equations, chart data and the speaker's notes in presentation order. It indexes those passages with their physical slide numbers and keeps local image previews for pictures, including grouped and cropped figures. Identical views within a deck share a preview. The Docker images include English Tesseract OCR. Transcription is bounded per deck, and small labels, equations drawn as pixels and animation can require inspection of the original.

The default `graph_extraction.powerpoint_mode: outline` builds a deck and slide hierarchy locally. Other documents in the same upload retain their configured concept extraction. Choose `model` for semantic concept cards across a presentation. Both modes keep the original evidence passages for answers.

Fast answers use retrieved passages and the exercise givens. For a question about a plot or diagram, the system can send up to two retrieved previews in a single additional call to the configured fast model. Choose a vision-capable fast model in Settings or use a local vision model on a self-hosted backend. Set `captioning.answer_figures: false` in `config/llm.yaml` for text and OCR only. A source quote highlights stored text. A figure reading is a model interpretation of the linked image. When the active browser workspace contains the matching PowerPoint passage and its images, opening a citation also shows those original figures.

On self-hosted Compose, a 153 MiB lecture fits with `LUMINRAG_MAX_UPLOAD_BYTES=201326592` in the backend environment file (`.env.selfhost` by default). Recreate the backend after changing the value. Upload at most 20 files per batch. Self-hosted volumes keep the source files and index on the user's machine. The hosted per-file ceiling is 128 MiB, and browser backup export has a 200 MiB archive limit.

For lecture questions in Fast dense mode, enable `vector_retriever.presentation_slide_context` to use related slide text and speaker notes. Enable `vector_retriever.presentation_query_facets` to search the slide titles and bodies for different parts of a question. These keyword matches share the existing reranking budget. The slide keyword index is built locally on first use and refreshed when the material changes.

For figure questions, `captioning.answer_figure_max_tokens` sets the answer reader’s image response allowance independently of ingestion captions. A value of 256 gave the local reader room for two panel descriptions on tested slides. Source links for composed figures open the contributing original pictures and any matched native caption.

With `generator.citation_audit` enabled, `generator.exercise_calculator` lets the existing review request supply arithmetic for exact local evaluation. Slides can establish the method and the question can supply the numbers. Check the method and its citation alongside the printed result. In Fast automatic mode, standalone requests such as “What is the mean of [4, 8, 12]?” run locally without a provider call. Lecture exports built with `intfloat/e5-small-v2` should be opened with that embedding model configured to reuse their saved vectors.

For a question comparing labeled PowerPoint pictures, the reader can also use the retrieved slide’s layout to decide whether to inspect the images. It matches alternatives named anywhere in the question, a printed series, or a reference to a uniquely identifiable slide topic against the captions positioned beside its pictures. When the slide text already identifies the requested attribute, the comparison can use that text directly. When the pictures supply the answer, the visual observation includes the native caption and the user can open both original sources. For a measurement on a named slide with two distinct native pictures, the reader can inspect both originals using their slide positions. A caption can be wider than its picture or printed over it. The reader links a caption only when its native text and placement identify one original. When a claim cites two pictures together, it also links the passage containing their verified labels. On explicit questions about overall brightness it also compares the two images’ mean grayscale values locally. The feature uses the existing vision-capable captioning provider and honors `captioning.answer_figures: false`.

With both `generator.citation_audit` and `generator.exercise_calculator` enabled, `generator.bind_exercise_operands: true` gives the reviewer short identifiers for numbers in the question and numbered evidence. The backend resolves those identifiers, checks source references and evaluates the bounded expression locally with exact fractions. A printed shape convention can supply its offset and stride in either direction. Count outputs must be nonnegative integers. When an exercise explicitly groups observations by value, the draft and the reviewer receive the exact observed frequencies. The reviewer still chooses the operation and applies any stated sampling conditions. The source and its stored character offsets stay intact. Set `bind_exercise_operands: false` to use the earlier arithmetic reviewer.

For a local evaluation, put only presentations in the training corpus, or leave exam PDFs in the same directory and the benchmark will skip them. Pass the exam prompts and scoring references separately. Every returned passage and verified quote is written to the results for grading.

```sh
python -m scripts.benchmark_lectures build --corpus ./test_benchmark_lecture --index /tmp/lecture-index
python -m scripts.benchmark_lectures run --index /tmp/lecture-index --cases ./questions.json --output /tmp/lecture-results.jsonl
```

Add `--generate --model MODEL` to evaluate answers with local Ollama. Add `--vision-model VISION_MODEL` to evaluate visual questions with a second local model.

### Resumable ingestion

Read `GET /api/health` for `features.resumable_uploads`, `upload_chunk_bytes`, `max_file_bytes`, `max_batch_bytes` and `max_batch_files`. Hosted requests use the workspace capability header. The client creates one random UUID4 for the batch and reuses it on retries.

| Endpoint | Purpose |
| --- | --- |
| `POST /api/ingest/uploads` | Send `{id, files: [{name, size, type, slides}]}`. Include the saved workspace generation. Creation returns ordered byte offsets and any previously admitted job ID. |
| `GET /api/ingest/uploads/{id}` | Recover all confirmed offsets and the job receipt. For a new batch, save the `Upload-Generation` response header on the initial 404 before posting its manifest. |
| `HEAD /api/ingest/uploads/{id}/files/{index}` | Read `Upload-Offset` and `Upload-Length` for a zero-based file index. |
| `PATCH /api/ingest/uploads/{id}/files/{index}` | Send a nonempty raw slice with its `Upload-Offset`, `Content-Length` and `Content-Type: application/offset+octet-stream`. A 204 response carries the new offset. |
| `POST /api/ingest/uploads/{id}/complete` | Submit the fully received batch to ingestion with the selected provider credentials. Repeated admission returns the same job ID in the current workspace. Poll `/api/ingest/jobs/{job_id}` for publication. |
| `DELETE /api/ingest/uploads/{id}` | Cancel an unfinished batch and release its staging allocation. |

Send `Tus-Resumable: 1.0.0` on file HEAD and PATCH requests. A 409 on PATCH means the client should read the checkpoint before sending more bytes. Creation and completion are LuminRAG-specific. [Design and recovery behavior](resumable-uploads.md)

### Model discovery and updates

Open **AI settings → Customize models** to refresh the provider list. Anthropic and OpenAI list the models accessible to the supplied key. OpenRouter and Ollama Cloud publish public catalogs. Local Ollama lists chat models installed on the configured server. OpenRouter catalog results can be reused for five minutes. Saved model IDs and private configuration overrides take precedence over the bundled recommendations.

The processing model (`fastModel`) handles routing, extraction and verification. The default answer model (`smartModel`) generates answers. Both the web app and server read the [recommended model IDs](../frontend/src/utils/modelDefaults.json).

Click the model name below the question box to choose another answer model from the connected provider. **More models** loads the searchable catalog. The choice takes effect on the next question and lasts until you reload the tab or save AI settings. It only overrides `X-LLM-Model-Smart` on query requests. Uploads keep their original settings. Use **AI settings → Customize models** to save a different default. A self-hosted session using the server's configuration shows **Server default** until you connect a provider in the browser.

The [model check](../.github/workflows/model-catalog.yml) runs on Mondays at 09:23 UTC and supports manual dispatch. Run it locally with `python3 scripts/check_model_catalog.py`. It checks published IDs, looks for newer versions in the same model family and tier, and verifies that the recommended local Ollama tags are available to pull. A failed run identifies a change to review or a catalog it could not read.

To promote a new default, confirm its price or local memory requirements, image input, structured output, and behavior with short token budgets. Update the shared recommendations, adjust offline presets and provider request options as needed, and rerun the check. Review brand-new model families separately because their names do not identify which existing tier they should replace.

Hosted requests carry `X-Workspace-Id` (canonical random UUID4). Provider operations additionally use `X-LLM-Provider`, `X-LLM-Key`, `X-LLM-Model-Fast` and `X-LLM-Model-Smart`. The UUID is a secret capability, so keep it out of URLs and logs. There is no application login in v1.

`X-LLM-Provider: ollama_cloud` selects Ollama Cloud with the same request-scoped
key and model headers. Its endpoint is fixed to `https://ollama.com/v1`; local
`ollama` remains self-hosted only. Cloud uses `max_tokens` and requests
`reasoning_effort: none`, which model-specific controls may interpret differently.
All Cloud structured requests use prompt JSON followed by Pydantic validation,
including when configuration previously selected a native-schema mode. No native
`response_format` or tool requirements are sent. Cloud HTTP requests cannot
inherit environment or server-configuration keys when request credentials are
absent, and no shared Cloud key belongs in the deployment environment.
See [Ollama's compatibility documentation](https://docs.ollama.com/api/openai-compatibility)
and [Cloud structured-output limitation](https://docs.ollama.com/capabilities/structured-outputs).

- `GET /api/llm/models` returns the selected provider’s model IDs and available capability metadata. Pass `X-LLM-Provider` and, for Anthropic or OpenAI, `X-LLM-Key`. Hosted callers also supply `X-Workspace-Id`. OpenRouter uses its public catalog directly.
- `GET /api/health`, `GET /api/ready`: public capabilities/readiness.
- `POST /api/query` returns ranked passages in `evidence`. The optional `context_passage_count` counts the prefix sent to the model, including a partial last passage. `cited_chunk_ids` identifies cited passages in that prefix. All-document requests also return `coverage_document_count`, the number of eligible documents in the workspace.
- `GET /api/workspace/status` reports `loaded` and `version`. Self-hosted servers also report `workspace_id`, which is null until a browser first backs up or imports the workspace.
- `POST /api/workspace/import` accepts a multipart `.lumin` file or `empty=true`. A browser switching a self-hosted server to another course sends the outgoing backup’s `previous_workspace_id` and `previous_version`. A changed owner or revision returns HTTP 409.
- `GET /api/workspace/export` returns a portable compute bundle. Self-hosted requests carrying an inactive `X-Workspace-Id` receive HTTP 409.
- `POST /api/graph/ops`: atomic ordered operations with sparse inverses.
- `GET /api/graph/duplicates`: same-type semantic merge suggestions.
- `DELETE /api/data`: clears only the selected knowledge base.

Unloaded caches return 409 with `code: workspace_not_loaded`. Hosted mode rejects legacy source/S3/global static routes. Imports reject unsafe paths, object arrays, incompatible NumPy headers, excessive member sizes and host-file references. SQL is parameterized; keys are omitted from logs/errors/archives. Request/file/model/graph/image limits bound shared compute. Public service still needs monitoring and appropriate capacity settings for real traffic.

Hosted limits use both the connection's peer and its workspace: 20 compute requests and five uploads per minute, with three new workspace imports per minute. Known workspace IDs can rehydrate within the upload allowance. Incoming bodies have a 15-second idle deadline and a five-minute total deadline; processing continues under its separate limits after the body completes. Configure only the exact trusted proxy addresses when deploying behind an ingress, since visitors sharing one peer address also share its allowance.

Office, PDF and slide parsing run in credential-free subprocesses with 60-second and 5 1 2 MiB limits, bounded output and cleanup. Spreadsheets additionally limit logical cells, including sparse gaps. Optional audio/video processing has duration, frame, decoded-byte and subprocess limits. Linux workers apply hard address-space/CPU/file limits; Windows uses the process-tree memory/time watchdog. These controls bound resource use; they are not a separate operating-system security sandbox against an unknown native-parser exploit.
