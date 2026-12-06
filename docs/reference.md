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

The central compute transport is backend/llm.py. FastEmbed supplies bge-small-en-v1.5 passages/query embeddings and the MiniLM ONNX cross-encoder reranker. Dense retrieval reranks its vector candidates. Graph retrieval searches graph nodes and expands connected concepts; hybrid combines graph and dense evidence. Both answer from retrieved source passages. The UI highlights the returned graph nodes. NumPy performs exact cosine search; NetworkX stores a directed multigraph, with one canonical edge per unordered semantic pair. MarkItDown converts Office/HTML/EPUB streams. The frontend uses React19, Sigma4, React Sigma6, Graphology, Dexie, fflate, Zustand and zundo.

Answer generation returns Markdown and supporting quotes in the same provider call. Each quote is checked against its numbered source passage before it can become a highlight. Invalid or missing quotes fall back to the source passage. PDF page offsets and slide metadata carry the location through retrieval, saved chat and document previews. React-PDF/PDF.js and docx-preview render originals lazily on the device. Word previews use a script-disabled frame, restricted resource policy and bounded archive validation.

Fast answers carry `verification_status: skipped`; failed verification calls carry
`unavailable`. Neither displays positive verification badges. Thorough mode
withholds an answer when its source check reports unsupported factual claims.
An AI review can still miss errors; exact quote matching verifies a quote's
location, not the truth of every statement in the answer.

Explicit multi-document comparisons and summaries use a separate 12,000-character
passage budget (`generator.multi_document_max_context_chars`); ordinary questions
keep 4,000 (`generator.max_context_chars`). The two settings are independent and
each configured value is used as is. Per-question source caps still apply, and
generation and answer verification see the same bounded numbered passages. A
larger budget does not guarantee answer quality or latency, and it adds no
provider calls and changes no provider or model.

`graph_extraction` in `config/llm.yaml` defaults to compact document extraction:
up to 64 same-source passages and 32,000 source characters per request, with
topics, subtopics and concise concept cards produced together. The original
retrieval passages and page/slide references stay unchanged. A slide and its
speaker notes form one extraction view, retaining every original passage ID.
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

Fast models handle routing, extraction and verification. Smart models generate answers. Both the web app and server read the [recommended model IDs](../frontend/src/utils/modelDefaults.json).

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
- `POST /api/query` returns all retrieved passages in `evidence`. Its `cited_chunk_ids` lists the passages cited in the answer that were included in the model context.
- `GET /api/workspace/status` reports `loaded` and `version`. Self-hosted servers also report `workspace_id`, which is null until a browser first backs up or imports the workspace.
- `POST /api/workspace/import` accepts a multipart `.lumin` file or `empty=true`. A browser switching a self-hosted server to another course sends the outgoing backup’s `previous_workspace_id` and `previous_version`. A changed owner or revision returns HTTP 409.
- `GET /api/workspace/export` returns a portable compute bundle. Self-hosted requests carrying an inactive `X-Workspace-Id` receive HTTP 409.
- `POST /api/graph/ops`: atomic ordered operations with sparse inverses.
- `GET /api/graph/duplicates`: same-type semantic merge suggestions.
- `DELETE /api/data`: clears only the selected knowledge base.

Unloaded caches return 409 with `code: workspace_not_loaded`. Hosted mode rejects legacy source/S3/global static routes. Imports reject unsafe paths, object arrays, incompatible NumPy headers, excessive member sizes and host-file references. SQL is parameterized; keys are omitted from logs/errors/archives. Request/file/model/graph/image limits bound shared compute. Public service still needs monitoring and appropriate capacity settings for real traffic.

Hosted limits use both the connection's peer and its workspace: 20 compute requests and five uploads per minute, with three new workspace imports per minute. Known workspace IDs can rehydrate within the upload allowance. Incoming bodies have a 15-second idle deadline and a five-minute total deadline; processing continues under its separate limits after the body completes. Configure only the exact trusted proxy addresses when deploying behind an ingress, since visitors sharing one peer address also share its allowance.

Office, PDF and slide parsing run in credential-free subprocesses with 60-second and 5 1 2 MiB limits, bounded output and cleanup. Spreadsheets additionally limit logical cells, including sparse gaps. Optional audio/video processing has duration, frame, decoded-byte and subprocess limits. Linux workers apply hard address-space/CPU/file limits; Windows uses the process-tree memory/time watchdog. These controls bound resource use; they are not a separate operating-system security sandbox against an unknown native-parser exploit.
