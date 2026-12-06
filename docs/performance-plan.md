# Workspace performance plan

## Graph

Open the graph across the workspace. On a wide screen, keep the text outline in a narrow rail and give the map the remaining width and height. On a phone, put the map first and keep the outline and Back within reach. Place expanded children using the actual space around their parent. Preserve the camera when opening a branch or returning from a concept.

Measure canvas area, overlaps between expanded nodes, cold open, first expansion, collapse, pan frame intervals, and network reads. Exercise a 10,000-topic map with 80,000 direct links and a branch containing 20,000 children. Check both hardware and software WebGL, keyboard navigation, phone widths, and reading sizes from 50% to 150%.

## Ingestion

Time parsing, embedding, graph extraction, and publication separately for a fresh upload, repeated material, and a single changed source. Count encoder inputs and provider calls alongside elapsed and CPU time. Reuse computations only when the inputs and model agree. Check text, order, source IDs, and the published index after retries or replacements.

## Questions

Profile the existing dense, graph, and hybrid retrieval paths and the cross-encoder that ranks passages before generation. Test whether repeated encodings and padded batches account for meaningful CPU time. Use the same local models, questions, and passages before and after each change. Check evidence order, citation IDs, source diversity, and relevance cutoffs. Report hosted generation latency separately when a timed provider is available.

## How to interpret the results

Use the same dataset, viewport, hardware mode, and sampling method for each comparison. Keep first use separate from repeated use. Record CPU time or work counts when an energy counter is unavailable. A comparison with another product requires both systems to answer the same questions over the same source material and a review of citation accuracy. LuminRAG's internal benchmarks measure its own changes.

## Results

These local medians compare the previous and updated implementations on identical fixtures. Browser timings include input handling and the frame that displays the result. Server timings include response serialization. The retrieval and ingestion rows isolate different operations and should be read independently.

| Operation | Previous | Updated |
| --- | ---: | ---: |
| Desktop graph canvas at 1440 × 900 | 483 × 403 px | 1071 × 754 px |
| Overlapping node pairs at Fit, 240 topics and 689 links on that desktop | 44 | 1 |
| Cold desktop graph open, 10,000 topics and 80,000 links | 2.80 s | 1.67 s |
| Expand / collapse a branch on the same map | 132 ms / 5.02 s | 49 ms / 48 ms |
| Topic-map API, 10,000 topics and 80,000 links, medians from two runs | 53–55 ms | 36–38 ms |
| Score 20,000 vectors of 384 dimensions and select five results | 472 µs | 357 µs |
| First ingestion, 64 passages with 40 distinct texts | 965 ms | 742 ms |
| Re-ingest one edited document after inserting a heading | 252 ms | 41 ms |
| Rerank 48 hybrid-retrieval candidates with the local cross-encoder | 2.35 s | 0.98 s |

**Graph.** The desktop browser comparison used Chromium 151 on a Ryzen 7 7800X3D and Radeon RX 7900 XT, with two fresh opens and six branch toggles in each direction per version. A 20,000-child branch reads 12 children on first expansion. Other roots stay visible and the camera stays in place. On the 390 px phone viewport, the smaller 240-topic fixture still had 29 overlapping node pairs at Fit, down from 61. Users can zoom or navigate the topic list when the entire map is dense.

The layout worker receives transferable numeric buffers, which avoids cloning the position data. Keeping the base map stable when a branch opens also avoids uploading all of its edges again. [MDN on transferable objects](https://developer.mozilla.org/en-US/docs/Web/API/Web_Workers_API/Transferable_objects) · [Sigma performance guide](https://www.sigmajs.org/how-to/technical/performance/)

On the large fixture with Chromium's software renderer, the first frame with all links restored after a touch pan took 9.5 s before and 1.59 s after the gesture fix. While the finger moved, the updated renderer skipped the 80,000 links on all 18 drag frames. It redrew the links once on release and stopped drawing while idle. The delay after release is still visible on software rendering.

**Energy.** Opening the large map, toggling a branch three times in each direction and panning twice used 778–784 J on the GPU board before the graph changes and 196–197 J afterward. The same sequence finished in 20.55 s and 4.57 s respectively. These are gross board-energy measurements from two runs per version, sampled every 200 ms. Whole-system energy and energy on a physical phone remain unmeasured.

**Rust.** The backend uses a dependency-free Rust library for selecting the highest vector scores and for ordering and deduplicating topic-map edges. The edge routine reuses a buffer of integer pairs and preserves self-loops. The vector routine reads the existing float32 score buffer, uses bounded storage for the usual small result counts, and breaks exact ties by the original row. Selecting the five winners alone took 167 µs before and 20 µs afterward on 20,000 scores. The topic-map test rotated warmed requests through the local FastAPI application and checked the response bytes on every run. The browser still renders with WebGL. Python coordinates the API and model calls, and ONNX Runtime executes model inference.

At 30,000 topics and 100,000 links, the two paired API measurements were 129 → 78 ms and 117 → 103 ms. Ingestion profiling guided the language choice there. Preparing 64 precomputed vector rows took 0.028 ms, compared with about 440 ms to index those passages with the embedding model. Reusing existing embeddings avoids the expensive inference call.

**Ingestion and questions.** The ingestion fixture uses three Markdown files and a four-page PDF. Parsing, embedding, storage, and publication are real. Graph classification uses a deterministic provider response. Identical text across sources is embedded once while each citation retains its own source ID. After the edit, the index encoded one passage instead of 21. All stored passage vectors matched the baseline byte for byte. On an entirely unique cold corpus, elapsed time was 1.025 s before and 1.059 s afterward. For the 48-candidate question, CPU time fell from 4.71 s to 1.97 s and all ranked IDs and four-decimal scores matched. Five-candidate ranking stayed near 34 ms. A separate warm local Qwen3.5-9B request returned a complete answer and a verified citation in 2.90 s. It was a single end-to-end smoke test.

## Reproducing the measurements

Build the Rust library and install the project dependencies using the [getting-started guide](getting-started.md). Use the same machine, power settings, model cache, and thread count for each build. The following commands run from the repository root.

```sh
python -m scripts.benchmark_native
python -m scripts.benchmark_ingestion --runs 5
python -m scripts.benchmark_ingestion --runs 5 --unique
python -m scripts.benchmark_questions --runs 5
pnpm --dir frontend build
pnpm --dir frontend preview --host 127.0.0.1 --port 4173
```

With the preview running, run the following in another terminal with Playwright Core and its Chromium available. The browser harness reports its actual graphics driver and intercepts workspace API reads with a deterministic fixture. Use `RENDERER=software` to exercise software WebGL.

```sh
RENDERER=hardware node scripts/benchmark-topic-map.cjs http://127.0.0.1:4173 10000 80000 20000
```

## Next measurements

1. Record time to first answer token, total answer time, citation accuracy and retrieval recall on the same questions and documents across LuminRAG and any competing service being evaluated.
2. Profile large, all-unique uploads with a real extraction provider. If parsing or graph assembly dominates local CPU time, prototype that stage in Rust and check output parity before switching it over. Keep provider wait time visible as its own measurement.
3. Measure touch latency and energy on a physical midrange phone, including a dense map after all its links become visible again.
