# LuminRAG glossary

**Topic expansion** is the set of branches a reader has opened in a workspace graph. A subtopic can have multiple parents. It stays expanded while at least one open parent displays it on its current page. The outline and map share this state.

**Source replacement** is ingestion of a new version of a previously uploaded source. An ingestion attempt prepares the replacement chunks, vector index and concept graph against a snapshot. Publication makes them visible together if the snapshot is still current.

**Knowledge revision** identifies the version of a workspace used to retrieve evidence for an answer. Changing source material or the meaning of the graph can invalidate an in-flight answer. A change to an illustration alone preserves the revision used by that answer.
