# Public benchmarks for lecture RAG

Five public benchmarks test slide search, evidence selection, graph traversal and follow-up questions. All retrieval and answer generation ran locally. Each score uses that dataset’s own evidence annotations. The original lecture suite remains the direct test of native PPTX speaker-note extraction.

The production changes shorten PowerPoint OCR waits, preserve whole words during chunking and offer E5-small-v2 as an embedding option. BGE remains the default. E5 improved slide retrieval and answer correctness on the lecture sample, while BGE produced more answers with complete citation support. The slide-context and multi-step search policies below are experiments.

## Slide retrieval across the full IBM TechSlides corpus

We indexed OCR from all 1,963 pages in 61 decks, including ten pages with empty OCR and one entire deck with no labeled target page. For each of the 1,354 question families we searched the same index twice, once with the published question and once with its strongest paraphrase. The score counts questions whose one labeled slide appears among the first five results before reranking or generation. [IBM TechSlides dataset](https://huggingface.co/datasets/ibm-research/REAL-MM-RAG_TechSlides_BEIR)

| First-stage search | Original wording | Strongest paraphrase |
| --- | ---: | ---: |
| Keyword search (BM25) | 1,106/1,354 (81.7%) | 683/1,354 (50.4%) |
| Embeddings (BGE-small) | 991/1,354 (73.2%) | 818/1,354 (60.4%) |
| LuminRAG conditional hybrid | 1,151/1,354 (85.0%) | 882/1,354 (65.1%) |

Relative to embedding search, hybrid rescued 179 original questions and lost 19. On paraphrases it rescued 134 and lost 70. The two wordings are paired observations of the same information need. IBM supplies slide images and page labels, so this test cannot grade native speaker notes, exact evidence sentences, or final answers.

## Native PowerPoint ingestion and chunk boundaries

LuminRAG parses slide text, speaker notes and picture evidence separately so each citation can identify its source. Its portable OCR timeout previously polled for child-process exit on Linux. The revised parser waits on a Linux process file descriptor when available and uses the existing timed wait elsewhere. The time limit and single-threaded OCR engine apply on both paths.

Across all 28 lecture decks and 1,550 slides, summed per-deck parser time fell from **227.84 to 199.43 seconds (12.5%)**. CPU time rose from 194.82 to 197.91 seconds. All native slide text, titles, notes, picture placements and preview bytes matched. Of 1,587 picture chunks, 708 carried OCR before and 740 after. Thirty-three gained OCR and one lost it under the time budgets. The additional OCR includes useful labels and imperfect equation transcriptions. Attached companion previews can differ when OCR changes a picture's ranking. In a separate four-deck serial check with opposite run orders, mean parser time fell from 21.43 to 16.64 seconds and all 214 picture captions and previews matched. These timings cover parsing. Whole-system energy and full upload-to-query latency require separate measurements.

The shared long-paragraph splitter now tries a word boundary after looking for a sentence break. A single word longer than the entire budget can still be divided. In a diagnostic that split every saved course passage at 450 characters, the previous fallback cut between two alphanumeric characters 58 times. The revised fallback did so once. The check used the existing exported text to isolate the splitter. Existing exports keep their original passages and citation offsets.

The course experiment holds BGE-small, a five-hit shortlist, the MiniLM reranker and a 4,000-character packed context constant. It compares native sections, one vector per whole slide, and 450-character note children, including retrieving a child then returning its original section or slide. It counts an exact span only when that text appeared in the final packed context on its annotated slide. The 31 exam questions use page labels, the 16 diagnostics use annotated evidence strings, and the earlier 12 answerable course questions have exact source spans. The new 12-question holdout includes seven questions requiring both the slide body and notes, three notes-only questions and two based on image OCR. All 23 reference spans were frozen before scoring. These designs follow the distinction between retrieval unit and reading context evaluated in Dense X Retrieval. [Dense X Retrieval](https://aclanthology.org/2024.emnlp-main.845/) · [Independent semantic chunking evaluation](https://aclanthology.org/2025.findings-naacl.114/)

| Search unit → unit shown to the reader | Vector rows | Complete evidence, earlier 12 | Complete evidence, new 12 | Median characters, new 12 |
| --- | ---: | ---: | ---: | ---: |
| Native section → same section | 4,169 | 9 | 6 | 1,872 |
| Whole slide → whole slide | 1,550 | 10 | 10 | 4,000 |
| Native section → its slide | 4,169 | 9 | 10 | 4,000 |
| Short note or native element → same element | 5,266 | 8 | 5 | 1,664 |
| Short note or native element → original section | 5,266 | 9 | 7 | 1,902 |
| Short note or native element → its slide | 5,266 | 9 | 10 | 4,000 |

All six policies found a reference slide on 28/31 exam questions. On the 16 diagnostics, complete text coverage ranged from 12 to 14. The whole-slide trial concatenated original passages for scoring. Production citations still need to identify the individual note, picture or slide-text passage. A separate trial kept those original IDs and added up to two complementary sections only if the full text fit the unused budget. That raised complete evidence on the new questions from 6 to 8, with mean prompt context growing from 2,095 to 2,623 characters. On four selected questions, the local reader went from 2 to 3 fully correct, while fully correct answers supported by verified quotes stayed at 2. Both graders agreed on all eight outputs. This policy remains experimental.

Three course presentations encoded math or arrows as private-use characters whose meaning depends on the run’s font. The PowerPoint reader now decodes supported Symbol and Wingdings characters using that font assignment. In the supplied decks this restored 53 glyphs, including 27 logical negations. All changes were checked against the original XML. Of 29,254 slide and speaker-note paragraphs, 40 changed. Reimporting the corrected course preserved all 1,442 assets and the embeddings for 4,150 unchanged passages. The other 19 passages received new embeddings. Existing exports contain the text from their original ingestion. [Unicode Symbol mapping](https://www.unicode.org/Public/MAPPINGS/VENDORS/ADOBE/symbol.txt) · [Wingdings character mappings](https://www.alanwood.net/demos/wingdings.html)

## Alternative embedding model

We compared the deployed BGE-small encoder with the English E5-small-v2 encoder. The E5 test used the author's quantized AVX-512 VNNI ONNX export, attention-mask mean pooling, document and query prefixes, and normalized 384-dimensional vectors. The BGE control reproduced every top-five rank from the four-deck TechSlides pilot. The full comparison used all the same OCR pages and the same questions for both models. [E5 model card](https://huggingface.co/intfloat/e5-small-v2) · [BGE model card](https://huggingface.co/BAAI/bge-small-en-v1.5)

| TechSlides top-five page hits | BGE-small | E5-small-v2 |
| --- | ---: | ---: |
| Embeddings, original wording | 991/1,354 | 1,098/1,354 |
| Embeddings, strongest paraphrase | 818/1,354 | 922/1,354 |
| Conditional hybrid, original wording | 1,151/1,354 | 1,199/1,354 |
| Conditional hybrid, strongest paraphrase | 882/1,354 | 930/1,354 |

On the 12 new lecture questions, the top five contained all annotated source chunks on 6 questions with BGE and 8 with E5. With conditional BM25 fusion, the counts were 8 and 9. Both models used 4,169 section vectors. Indexing the 3,879 unique course passages took 168 seconds with BGE and 102 seconds with E5. With the index warm, median query embedding plus exact search was 10.70 ms with BGE and 5.40 ms with E5. This compares the two tested ONNX exports on one Ryzen 7 7800X3D. Model timing can vary with the CPU's instruction set. No electricity measurements were taken. [Sentence Transformers guidance on ONNX quantization](https://sbert.net/docs/sentence_transformer/usage/efficiency.html)

We then passed each model’s top five dense results through the same MiniLM reranker, 4,000-character context formatter and local Qwen3.5-9B Fast reader on the new 12 questions. Both blinded graders agreed on all 24 outputs. **BGE produced 7/12 fully correct answers, 5 with quotes supporting every material claim. E5 produced 9/12 fully correct, 3 with complete quote support.** Reader time was similar at around four seconds per answer. This result supports offering E5 as an option while keeping BGE as the default. These 12 questions were authored from this course; they do not establish a general answer-quality ranking.

## End-to-end lecture answer checks

The lecture answer benchmark imports the exported course into a temporary workspace and asks the Fast dense query endpoint each question. The runner accepts a prompt-only JSON array. Keep the answers, scoring rubrics and original-image annotations in separate files. A source link counts as supporting a claim when the original passage or linked figure supports it. Highlight coverage counts only the exact excerpts returned to the user. Score correct abstentions separately from evidence coverage on answerable questions. This distinction follows work on end-to-end citation evaluation and on answers that combine several passages or excerpts. [ALCE evaluation](https://aclanthology.org/2023.emnlp-main.398/) · [IBM CLAPnq](https://research.ibm.com/publications/clapnq-cohesive-long-form-answers-from-passages-in-natural-questions-for-rag-systems)

The following settings in `config/llm.yaml` default to `false`.

- `vector_retriever.presentation_slide_context` widens the default five-passage Fast dense search to twelve candidates, reranks them, then reads the body, notes and picture text on the highest-ranked slides until it fills the existing character budget. The returned sources retain their original IDs and offsets. Explicit slide lookups and requests with a custom source limit or relevance threshold keep their original behavior.
- `vector_retriever.presentation_figure_keyword_search` blends local keyword and vector results for explicit PowerPoint figure questions. A warm lookup on the course took about 1 ms. It uses the existing SQLite index.
- `generator.citation_audit` spends one additional provider call on a source-grounded draft. The reviewer selects numbered excerpts, can cite an observed PowerPoint figure directly, and receives exact arithmetic checks for supported numeric equalities. The backend resolves its selections to the original passages. An unavailable review or an invalid set of selections preserves the draft. Self-hosts can run both inference stages locally.

Two independent agent reviewers graded 34 course questions with frozen rubrics, including seven that the slides cannot answer. A correct answer had to cover all requested parts and avoid additional material errors. A fully supported answer had to establish every material claim using the cited documents. The reviewers checked original slide pixels for figure claims.

| Local configuration | Fully correct | Links supporting the associated statement | Answerable questions with full citation support | Answerable questions with full text highlight support |
| --- | ---: | ---: | ---: | ---: |
| Prior Qwen3.5-9B, passage retrieval | 24/34 | 43/46 | 17/27 | 10/27 |
| Qwen3.5-27B, BGE and slide context, before review | 28/34 | 64/71 | 20/27 | 17/27 |
| Same 27B drafts after evidence review | 30/34 | 69/72 | 23/27 | 19/27 |
| Final 27B, E5, 8,000 characters, figure keywords and review | 32/34 | 59/61 | 25/27 | 21/27 |

The final settings took a median 27.31 seconds and averaged 1.881 GPU-board Wh per academic question. The two outstanding errors were an omitted count of image completions and an incorrect conclusion about local density under a shear. Five academic questions exercised the final image path. The other 29 saved responses had identical model inputs and were carried over from the matching E5 run. On five additional figure questions used in development, all five responses linked the requested original pictures. Four gave completely accurate descriptions. The remaining response described a background gradient as solid blue.

For the final blind check, two reviewers froze eight new questions and verified the key against the original course materials before inference. The application ran the selected configuration once. Both reviewers judged 6/8 answers fully correct, including both justified abstentions. Four of the six answerable questions had full source support and three had complete text-highlight support. Eighteen of 20 issued markers supported their associated claims. Retrieval missed the relevant passages for a Wasserstein-distance calculation. For a ControlNet comparison, retrieval returned the annotated sources, but the reader attributed a deer to the wrong panel and omitted the moon.

Both the prior 9B and the reviewed 27B correctly abstained on all seven unsupported questions. On ten matched questions, the reviewed 27B took a median 21.86 seconds and averaged 1.414 GPU-board Wh per request. The reviewed 9B took 8.01 seconds and averaged 0.508 Wh. Hardware was a Radeon RX 7900 XT. These measurements exclude CPU and system power. On the full 34 questions, the reviewed 9B with slide context scored 22/34. The benefit depended on the reader.

With the same five retrieved passages on 22 matched 9B questions, the prior response instructions scored 18/22 completely correct and 13/17 fully source-supported. The compact reader scored 17/22 and 9/17. Ordinary one-pass generation uses the previous length and citation instructions. The evidence-first instructions apply to the optional slide-context and citation-review profiles.

On the course practice midterm and final, the 27B with E5, a 4,000-character slide context and citation review earned full credit from both reviewers on 52 of 70 subparts, or 144 of 200 available points. Both reviewers judged 21 of the 31 whole questions fully correct and 48 of 70 subparts fully supported by their cited sources. Some lecture slides contain worked versions of practice problems. The rubric was derived from the exam questions, and each subpart received either all or none of its points.

The raw PowerPoints, per-question output and verified answer keys stay outside the tracked repository. The benchmark command uses the local model alias `lecture-local`.

```sh
python -m scripts.benchmark_lecture_answers course.lumin prompts.json answers.jsonl \
    --server http://127.0.0.1:18785 --figures \
    --options '{"vector_retriever":{"model":"intfloat/e5-small-v2","presentation_slide_context":true,"presentation_figure_keyword_search":true},"generator":{"citation_audit":true,"max_context_chars":8000}}'
```

## Local reader, slide search and arithmetic checks

On 31 practice-exam questions, adding a local title-and-body slide search increased the number with at least one suggested source in the packed context from 26 to 30. In 24 paired warm CPU retrieval runs, the median time through reranking and packing went from 428 to 300 ms. Both paths reranked twelve candidates. Across 96 IBM TechSlides question families, the top-five page hit count stayed at 87 on original wording and went from 69 to 71 on the hardest paraphrases. These are retrieval scores. An extra search using words from the model’s draft reduced exam coverage and was excluded. [IBM REAL-MM-RAG benchmark](https://huggingface.co/datasets/ibm-research/REAL-MM-RAG_TechSlides_BEIR)

The next local comparison used the same Qwen3.8-27B quantization and 8,000-character passage budget on both sides. On 28 deliberately hard development questions, complete answers rose from 21 to 24 and complete source support from 14 to 17 of the 23 questions that required course evidence. The remaining five consisted of one requested abstention and four self-contained arithmetic problems. All eight practice-exam diagnostic answers were correct in both runs. Complete linked support rose from five to seven of those answers. GPU board energy totaled 27.32 Wh and 25.78 Wh across the eight. These single-run measurements exclude other system components.

The calculator executes bounded arithmetic with exact rational inputs. A model can select the wrong operation or apply a worked example to the wrong condition. Grading therefore checks the method, stated inputs and actual evidence as well as the computed value. Standalone named arithmetic uses a deterministic parser. The experiment’s use of a separate calculation step follows the distinction between choosing an operation and executing it in the Program of Thoughts research. [Program of Thoughts](https://arxiv.org/abs/2211.12588)

### Independent lecture test

We froze the code, course, settings and answer key before running 12 new questions. Two agent graders independently checked the answers against the original PowerPoint passages and pictures. They agreed on every total below.

| One run on the frozen course | Result |
| --- | ---: |
| Entire answer correct | 10/12 |
| Fully correct on answerable questions | 8/10 |
| Justified abstentions on unsupported questions | 2/2 |
| Answerable questions with complete support at the cited sources | 7/10 |
| Source-dependent claims supported by a local citation | 15/20 |
| Distinct citation markers relevant wherever used | 20/22 |
| Answerable questions fully supported by highlighted text | 4/10 |
| Exact text offsets for returned highlights | 32/32 |

The incorrect answers used the total frame count in place of the number of frames after the first, and failed to inspect the pictures on a correctly retrieved slide. A third answer computed the correct density but omitted the source for the inverse volume adjustment. The median request took 27.02 seconds on one RX 7900 XT. All twelve used 22.72 Wh of measured GPU board energy. No paid provider was used.

On the separate 78-question known bank, the frozen version answered 68/78 correctly and fully supported all material claims on 55/69 answerable questions. It correctly declined all nine unsupported questions. For the 55 with an earlier same-model run, fully correct answers improved from 49 to 53, and fully correct plus completely sourced answers from 36 to 42 of 46 answerable questions. The 33 cases run live on both versions had median latency of 24.38 and 23.96 seconds, and total GPU board energy of 54.42 and 54.93 Wh respectively. Other answers with identical provider requests reused saved model outputs and were excluded from the timing comparison.

The follow-up study compares proposed changes with 1,652 public SlideVQA questions and a replay of 34 previously graded answers. [Next experiments for lecture answers and citations](rag-improvement-plan.md)

## Native picture routing and arithmetic

The local Qwen3.8-27B reader was evaluated on eight previously graded questions selected before development. The first implementation improved completely correct answers from 5/8 to 8/8 and complete citation support from 4/7 to 6/7 answerable questions. Two independent graders checked the original slides and agreed. The reader correctly paired both bedroom photographs with their native labels and recovered the video grid of 6 × 10 × 14. It computed the conditional mean of ½ correctly but did not cite the rule connecting that mean to minimum squared error.

On an independently prepared eight-slide teaching deck, both the original and the first implementation scored 8/10 fully correct and 7/9 answerable questions with complete source support. Neither read the pictures for the two visual questions, even though retrieval returned the correct original objects. Development then used these cases to improve gallery routing. The revised router accepts a reference to an identifiable gallery or to two native captions anywhere in the question. The arithmetic reviewer distinguishes question values, cited method parameters and worked-example values. [Configuration](reference.md#powerpoint-lectures)

On the exposed ten-question replay, the released version answered 10/10 correctly and fully sourced 9/9 answerable cases. The two visual questions each triggered a single image-bearing request. All eight controls avoided vision. Median latency increased from 12.89 to 13.47 seconds and mean GPU board energy increased from 0.879 to 0.893 Wh per question.

On a second blind check using six fresh questions from the original course, both systems scored 3/6 fully correct and 2/5 completely sourced among answerable questions. Both failed to read the original pictures for the three visual questions. The reader now has a separate path for questions requesting a visible measurement from a named slide with two native pictures. It preserves both originals, their slide positions and any verified caption spans. On the exposed replay, the publication candidate answered 6/6 correctly, with complete original-source support on 5/5 answerables. It read the pictures in all three cases that required them and used text for the other three. Median request latency on this set increased from 19.97 to 23.76 seconds, and mean GPU board energy from 1.19 to 1.50 Wh.

The final blind check used four further questions on different real lecture slides. Both the original reader and the revised reader scored **2/4 fully correct**, with **1/3 answerable questions completely sourced**. Both missed the location of an enlarged image detail and the meaning of a symbol on another slide. Neither made an image request on these two visual questions. The two other questions were handled correctly, including the one with insufficient information. The test is too small to estimate course-wide accuracy.

Across 90 previously recorded lecture questions, a replay through ordinary retrieval reached the vision provider on 15 questions with the original router and 16 after review. The replay intercepted the calls before inference. The only additional request was the bedroom photo comparison. The reviewer also checks that each measurement in a multi-image comparison links to the original that supplies it. In the repaired brightness example, the comparison links both original pictures and the exact printed labels that identify them. The identified picture also supports the grid count. These citation checks include original image evidence. A text highlight alone cannot establish the color or shape of a pictured object.

To reproduce this profile with a local vision-capable server serving the `lecture-local` alias, import a course encoded with E5 and run the normal query benchmark.

```sh
python -m scripts.benchmark_lecture_answers course.lumin prompts.json answers.jsonl \
    --server http://127.0.0.1:18787 --figures \
    --options '{"vector_retriever":{"model":"intfloat/e5-small-v2","presentation_slide_context":true,"presentation_figure_keyword_search":true,"presentation_query_facets":true},"generator":{"citation_audit":true,"exercise_calculator":true,"bind_exercise_operands":true,"max_context_chars":8000},"captioning":{"answer_figure_max_tokens":256}}'
```

## Evidence selection

**IBM CLAPNQ** supplies an answer-bearing paragraph and annotator-selected sentences. We gave each selector 600 characters, counting spaces and keeping complete sentences. The control scans sentences in source order and skips any that no longer fit. The candidate ranks sentences against the question with LuminRAG’s existing MiniLM cross-encoder, packs them into the same budget, and returns them in source order. A question passes if the selection contains every sentence from at least one valid annotator’s evidence set. Annotations never enter the ranker. [IBM CLAPNQ](https://research.ibm.com/publications/clapnq-cohesive-long-form-answers-from-passages-in-natural-questions-for-rag-systems)

| Answerable development split | Questions with complete evidence |
| --- | ---: |
| Sentences in source order | 129/299 |
| Sentences ranked against the question | 185/299 |
| Best possible selection using the labels | 262/299 |

One of the 300 questions had no labeled supporting sentence. Of the 299 scored, 53 entire passages fit. Ranking gained 71 questions and lost 15 relative to source order. On the 246 passages requiring compression, median selection time was about 35 ms on a Ryzen 7 7800X3D using two model threads. This tests a budget for one passage. The application’s total context budget covers multiple passages.

### Did the reader use the selected evidence?

We sampled eight answerable and eight unanswerable development questions by a fixed hash, restricting both groups to passages longer than 600 characters. We generated two answers per question with the same local Qwen3.5-9B and the application's Fast generator, using source-order or ranked selection. Two independent agent graders saw the question, displayed passage, published reference answers, generated answer, and verified quotes. The selection method was hidden. For the strictest score, quotes had to support all material claims. A correct abstention counted separately.

| Fast reader outcome | Source order | Ranked sentences |
| --- | ---: | ---: |
| Fully correct on answerable questions | 2/8 | 4/8 |
| Fully correct with verified support on answerable questions | 0/8 | 1/8 |
| Correct abstentions on unanswerable questions | 7/8 | 7/8 |

The graders agreed on strict support for all 32 outputs and on correctness for 30. Both produced the same table. Median generation time over the 16 questions was 2.23 seconds for source order and 2.09 seconds for ranked evidence on an RX 7900 XT. This sample is too small for a speed claim. The much larger sentence-retention gain gives a reason to test this selector further, while the low citation score shows where the reader still fails.

## Finding both supporting documents

The **HotpotQA** distractor pilot uses 100 bridge questions and 100 comparisons, sampled by a fixed hash from the development split. Each question has two supporting titles. For 199 questions the candidate pool has ten paragraphs. One has two. The bridge/comparison labels are used only to sample and score. Titles are sorted before indexing so input order cannot favor the labeled paragraphs. [HotpotQA](https://hotpotqa.github.io/)

| Method | Both supporting titles in top 2 | Both in top 5 |
| --- | ---: | ---: |
| Embeddings (BGE-small) | 135/200 | 182/200 |
| Keyword search (BM25) | 71/200 | 154/200 |
| Reciprocal rank fusion | 113/200 | 185/200 |
| Fusion plus one literal title link | 131/200 | 192/200 |
| Fusion plus a selective title link | 131/200 | 191/200 |

The selective rule follows a title mentioned in the leading paragraph when the question names fewer than two candidate titles. It was eligible on 107 questions and changed the ranking on 26. At depth two, it improved bridge questions from 47/100 to 66/100. Embeddings alone retrieved both titles on 87/100 comparisons, ahead of selective linking at 65/100. The link is a local lookup among the supplied candidates. Open-corpus search and a model-driven retry require separate tests.

## When neighboring passages displace other evidence

**QMSum** supplies human-labeled transcript turn ranges for specific meeting questions. We searched within each supplied meeting on all 244 such queries in the official test split. There are 35 meetings, divided into 3,474 consecutive passages of up to 96 spoken words. Both arms select five passages. One uses BM25 alone. The other keeps its three strongest hits and favors their immediate neighbors for the two remaining places. [QMSum](https://aclanthology.org/2021.naacl-main.472/)

| Five-passage policy | Questions touching every labeled range | Mean fraction of relevant words retrieved |
| --- | ---: | ---: |
| BM25 | 183/244 | 26.9% |
| BM25 with neighboring passages | 153/244 | 29.3% |

Neighbors recovered more words from nearby discussions but displaced evidence from other parts of the meeting. For the 38 questions with multiple labeled ranges, the number touching all ranges fell from 15 to 9. The 37 general summary questions have no span labels and were excluded. This experiment tests chronological links. Directed concept relationships and course-wide synthesis remain separate questions.

## When a second local search pays off

**IBM MTRAG-UN** tests follow-up questions against four published corpora, with 507 turns and 366,479 passages. We ran each question against its complete domain index. For a short or referential follow-up, the system checks whether the leading BM25 passage already contains terms from the previous user question. If too few are present, it runs one local search adding up to eight earlier terms. Only user messages enter the query. We compared replacing the first ranking with keeping its top two hits and filling the remaining three places from the retry. We added that second policy after observing the Cloud replacement result and before scoring it on the other three domains. [IBM MTRAG-UN release](https://github.com/IBM/mt-rag-benchmark/tree/e0970de1b1207c2a9506adf238e6e1a22037e38a/mtragun-human) · [Paper](https://aclanthology.org/2026.findings-acl.503/)

| Top-five policy | At least one labeled passage | Every labeled passage |
| --- | ---: | ---: |
| Current question only | 164/332 | 70/332 |
| Replace results on retry | 171/332 | 68/332 |
| Keep the first two hits on retry | 176/332 | 73/332 |

The rule triggered on 235/507 turns, including 89 with no labeled evidence. Only the 332 turns with positive relevance judgments enter the retrieval scores. For 11 of those, the complete reference set exceeds five passages. Keeping the first two hits changed complete-evidence coverage from 17 to 16 on Cloud, 24 to 27 on government, 7 to 7 on finance and 22 to 23 on CLAPNQ. A gain of three complete evidence sets for 235 extra local searches is a modest return. Measure answer quality and latency before using that rule on every follow-up. These retrieval results cannot score whether the assistant should ask a clarifying question.

## Reproduction

Run from the repository root in the backend Python environment with the pinned BGE-small and MiniLM snapshots. The Parquet readers use PyArrow, and the slide reader requires English Tesseract. These tools are benchmark-only. Keep source downloads and per-question outputs outside the tracked tree. The following commands assume that the working directory has a writable `.tmp` directory.

```sh
mkdir -p .tmp/public-rag
data=.tmp/public-rag
clap=https://raw.githubusercontent.com/primeqa/clapnq/c508d78d8c5c2eecbf172fcf5f789004206e11fb/annotated_data/dev
for split in answerable unanswerable; do
    curl -fL "$clap/clapnq_dev_$split.jsonl" -o "$data/clapnq_dev_$split.jsonl"
done
hf download hotpotqa/hotpot_qa --repo-type dataset \
    --revision 1908d6afbbead072334abe2965f91bd2709910ab \
    --include 'distractor/validation-00000-of-00001.parquet' --local-dir "$data/hotpot"
hf download ibm-research/REAL-MM-RAG_TechSlides_BEIR --repo-type dataset \
    --revision 614ad5cac2edd86756045f04075d335a3825a692 \
    --include 'corpus/*' 'queries/*' 'qrels/*' --local-dir "$data/techslides"
export LUMINRAG_SKIP_DOTENV=1 LUMIN_MODEL_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.benchmark_clapnq "$data/clapnq_dev_answerable.jsonl"
python -m scripts.benchmark_hotpot "$data/hotpot/distractor/validation-00000-of-00001.parquet"
python -m scripts.benchmark_graph_context
python -m scripts.benchmark_techslides "$data/techslides" --decks 61
```

For the course comparisons, supply the original PPTX directory, its exported course and the frozen question files from the local lecture benchmark. The model comparison uses a separate vector cache keyed by the ordered corpus and model revision.

```sh
course=test_benchmark_lecture/results
holdout="$course/public-benchmarks/chunking-holdout.json"
python -m scripts.benchmark_pptx_ocr test_benchmark_lecture --workers 2
python -m scripts.benchmark_lecture_chunking "$course" --holdout "$holdout"
python -m scripts.benchmark_embeddings --hybrid --vector-cache "$data/vectors" \
    course "$course/Generative Visual Computing.lumin" "$course/ibm-study" --holdout "$holdout"
python -m scripts.benchmark_embeddings --hybrid --vector-cache "$data/vectors" \
    techslides "$data/techslides" --decks 61 --ocr-workers 4 --ocr-cache "$data/techslides-ocr.json"
```

For multi-turn retrieval, download each released corpus and the matching relevance judgments at the same revision.

```sh
repo=https://raw.githubusercontent.com/IBM/mt-rag-benchmark/e0970de1b1207c2a9506adf238e6e1a22037e38a
curl -fL "$repo/mtragun-human/generation_tasks/reference.jsonl" -o "$data/mtrag-tasks.jsonl"
for domain in cloud govt fiqa clapnq; do
    curl -fL "$repo/corpora/passage_level/$domain.jsonl.zip" -o "$data/$domain.jsonl.zip"
    curl -fL "$repo/mtragun-human/retrieval_tasks/qrels/$domain.tsv" -o "$data/$domain.tsv"
    python -m scripts.benchmark_mtrag_retry "$data/$domain.jsonl.zip" \
        "$data/mtrag-tasks.jsonl" "$data/$domain.tsv" --domain "$domain"
done
```

For the paired reader check, run a local llama.cpp server with the same Qwen3.5-9B Q4_K_M weights. Use the Fast generator with a 1,024-token output cap and a single local provider. Two blinded graders review the shuffled answers against the references and verified quotes. Keep the generated arm key separate until grading finishes.

```sh
llama-server -m /path/to/Qwen3.5-9B-Q4_K_M.gguf --host 127.0.0.1 --port 18784 \
    -c 6144 -np 1 -t 4 -ngl 99 --reasoning off --no-cache-prompt --offline \
    --temp 0 --seed 3179 --alias lecture-local
# In the benchmark shell
python -m scripts.benchmark_clapnq_reader "$data/clapnq_dev_answerable.jsonl" \
    "$data/clapnq_dev_unanswerable.jsonl" "$data/reader"
PYTHONPATH=. python "$course/public-benchmarks/course-reader.py" "$data/vectors" "$data/course-reader"
```
