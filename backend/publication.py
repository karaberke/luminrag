"""Publish a durable change and expose its graph and index as one workspace revision."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from backend.graph.graph_builder import GraphBuilder
from backend.retrieval.vector_retriever import VectorIndex
from backend.utils.recovery import PublicationOutcome, RecoveryError
from backend.utils.state import bump_epoch
from backend.workspace import StateProxy


T = TypeVar("T")


class RevisionUnavailable(RecoveryError):
    """A durable revision could not be safely installed in the running server."""


@dataclass
class WorkspacePublisher:
    """Bound to one workspace and its durable writer under the mutation lock."""

    state: StateProxy
    write_storage: Callable
    advance_revision: Callable[[], int]
    fence_storage: Callable[[str], None]

    def publish(
        self,
        files: list[tuple[Path | None, Path]],
        commit: Callable[[str], T],
        *,
        graph: GraphBuilder,
        index: VectorIndex | None,
        index_loaded: bool,
        committed_message: str,
        replaces_workspace: bool = False,
        finish_adoption: Callable[[], None] | None = None,
        expected_sql_bytes: int = 0,
        outcome: PublicationOutcome | None = None,
    ) -> T | None:
        """Return after the durable commit and its in-memory revision are both installed."""
        if self.state.storage_error:
            raise RevisionUnavailable(self.state.storage_error)
        outcome = outcome if outcome is not None else PublicationOutcome()
        try:
            result = self.write_storage(files, commit, outcome=outcome, expected_sql_bytes=expected_sql_bytes)
            self.state.graph_builder = graph
            self.state.graph_loaded = bool(graph.node_count())
            self.state.vector_index = index
            self.state.index_loaded = index_loaded
            if self.state.illustration_worker is not None:
                self.state.illustration_worker.reset(graph, self.state.store)
            if replaces_workspace:
                bump_epoch()
            if finish_adoption is not None:
                finish_adoption()
            self.advance_revision()
        except BaseException as exc:
            if outcome.status == "committed":
                reason = f"{committed_message}, but the server needs to restart before using it."
            elif outcome.status == "pending":
                reason = "Publication needs recovery; restart the server before using the materials."
            else:
                raise
            self.fence_storage(reason)
            if isinstance(exc, Exception):
                raise RevisionUnavailable(reason) from exc
            raise
        return result
