"""The new passages, original files and retired sources of one staged upload."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import networkx as nx

from backend.schemas import Chunk
from backend.utils.assets import LegacyReplacement, plan_retired_assets
from backend.utils.uploads import StagedFile, UploadRejected, resolve_raw_source


@dataclass(frozen=True)
class SourceReplacement:
    incoming: list[Chunk]
    passages: list[Chunk]
    source_ids: set[str]
    replaced_ids: set[str]
    retired_chunk_ids: list[str]
    _previous: list[Chunk]
    _originals: list[StagedFile]
    _legacy: list[LegacyReplacement]
    _raw_root: Path

    @classmethod
    def prepare(
        cls, staged: list[StagedFile], incoming: list[Chunk], previous: list[Chunk], raw_root: Path
    ) -> SourceReplacement:
        modalities = {chunk.source_id: chunk.modality for chunk in incoming}
        originals = [item for item in staged if item.source_id in modalities]
        old_modalities: dict[str, set[str]] = {}
        for chunk in previous:
            old_modalities.setdefault(chunk.source_id, set()).add(chunk.modality)

        legacy = []
        resolved_raw = raw_root.resolve()
        for item in originals:
            stem = Path(item.original_filename).stem
            modality = modalities[item.source_id]
            compatible = {"pdf", "slide"} if modality in {"pdf", "slide"} else {modality}
            if stem == item.source_id or stem not in old_modalities or not old_modalities[stem] <= compatible:
                continue
            path = resolve_raw_source(raw_root, item.original_filename)
            if path is not None and path.parent == resolved_raw:
                legacy.append(LegacyReplacement(stem, modality, path))

        source_ids = set(modalities)
        replaced_ids = source_ids.union(item.source_id for item in legacy)
        passages = []
        retired_chunk_ids = []
        for chunk in previous:
            if chunk.source_id in replaced_ids:
                retired_chunk_ids.append(chunk.id)
            else:
                passages.append(chunk)
        passages.extend(incoming)
        return cls(
            incoming=incoming, passages=passages, source_ids=source_ids, replaced_ids=replaced_ids,
            retired_chunk_ids=retired_chunk_ids, _previous=previous, _originals=originals,
            _legacy=legacy, _raw_root=raw_root,
        )

    def publication_files(
        self, artifacts: list[tuple[Path, Path]], live_graph: nx.Graph, candidate_graph: nx.Graph,
        processed_root: Path, *, keep_originals: bool,
    ) -> list[tuple[Path | None, Path]]:
        files: list[tuple[Path | None, Path]] = []
        if keep_originals:
            raw_root = self._raw_root.resolve()
            for item in self._originals:
                destination = (raw_root / item.source_id / item.filename).resolve()
                if raw_root not in destination.parents:
                    raise UploadRejected("Unsafe source path.")
                files.append((item.path, destination))
        files.extend(artifacts)
        retired = plan_retired_assets(
            self._previous, self.passages, self.replaced_ids, live_graph, candidate_graph,
            raw_root=self._raw_root, processed_root=processed_root, legacy_replacements=self._legacy,
        )
        destinations = {destination.resolve() for _, destination in files}
        files.extend((None, path) for path in retired if path.resolve() not in destinations)
        return files
