"""Deterministic lifecycle management for discovery search queries."""

from dataclasses import dataclass
from uuid import NAMESPACE_URL, uuid5

from pydantic import TypeAdapter, ValidationError

from agentic_scraper.models.common import LanguageCode
from agentic_scraper.models.discovery import (
    ManagedSearchQuery,
    QueryOrigin,
    QueryReformulationResult,
    SearchQuery,
)
from agentic_scraper.models.planning import CollectionPlan

_LANGUAGE_ADAPTER = TypeAdapter(LanguageCode)


@dataclass(frozen=True, slots=True)
class QueryQueueUpdate:
    """Immutable outcome of adding queries to a managed queue."""

    pending: tuple[ManagedSearchQuery, ...]
    added_count: int
    duplicate_count: int
    warnings: tuple[str, ...] = ()


class QueryManager:
    """Initialize, deduplicate, and extend a deterministic logical query queue."""

    def initialize(self, plan: CollectionPlan, *, max_results: int) -> QueryQueueUpdate:
        """Create plan-derived queries while preserving applicable constraints."""
        language, warnings = self._default_language(plan)
        managed = tuple(
            ManagedSearchQuery(
                query=SearchQuery(
                    query_id=uuid5(
                        NAMESPACE_URL,
                        f"{plan.request_id}:plan:{index}:{self._text_key(text)}",
                    ),
                    query=text,
                    language=language,
                    geographic_scope=plan.search_strategy.geographic_scope,
                    excluded_domains=plan.collection_constraints.user.excluded_domains,
                    max_results=max_results,
                ),
                origin=QueryOrigin.PLAN,
                rationale="Initial query supplied by the validated collection plan.",
            )
            for index, text in enumerate(plan.search_strategy.queries)
        )
        update = self.add((), (), managed)
        return QueryQueueUpdate(
            pending=update.pending,
            added_count=update.added_count,
            duplicate_count=update.duplicate_count,
            warnings=warnings,
        )

    def from_reformulation(
        self,
        plan: CollectionPlan,
        result: QueryReformulationResult,
        *,
        pending: tuple[ManagedSearchQuery, ...],
        executed: tuple[ManagedSearchQuery, ...],
        max_results: int,
    ) -> QueryQueueUpdate:
        """Convert validated proposals without allowing plan constraints to change."""
        parent_ids = tuple(item.query.query_id for item in executed)
        proposals = tuple(
            ManagedSearchQuery(
                query=SearchQuery(
                    query_id=uuid5(
                        NAMESPACE_URL,
                        (
                            f"{plan.request_id}:reformulation:{index}:"
                            f"{self._text_key(proposal.query)}:{proposal.language or ''}"
                        ),
                    ),
                    query=proposal.query,
                    language=proposal.language,
                    geographic_scope=plan.search_strategy.geographic_scope,
                    excluded_domains=plan.collection_constraints.user.excluded_domains,
                    max_results=max_results,
                ),
                origin=QueryOrigin.REFORMULATION,
                rationale=proposal.rationale,
                parent_query_ids=parent_ids,
            )
            for index, proposal in enumerate(result.queries)
        )
        return self.add(pending, executed, proposals)

    def add(
        self,
        pending: tuple[ManagedSearchQuery, ...],
        executed: tuple[ManagedSearchQuery, ...],
        proposals: tuple[ManagedSearchQuery, ...],
    ) -> QueryQueueUpdate:
        """Append only queries whose exact semantic constraint tuple is new."""
        known = {self.identity(item.query) for item in (*pending, *executed)}
        accepted = list(pending)
        duplicates = 0
        for proposal in proposals:
            identity = self.identity(proposal.query)
            if identity in known:
                duplicates += 1
                continue
            known.add(identity)
            accepted.append(proposal)
        return QueryQueueUpdate(
            pending=tuple(accepted),
            added_count=len(accepted) - len(pending),
            duplicate_count=duplicates,
        )

    @staticmethod
    def select(
        pending: tuple[ManagedSearchQuery, ...],
    ) -> tuple[ManagedSearchQuery | None, tuple[ManagedSearchQuery, ...]]:
        """Select the oldest pending query using stable FIFO ordering."""
        if not pending:
            return None, ()
        return pending[0], pending[1:]

    @classmethod
    def identity(cls, query: SearchQuery) -> tuple[object, ...]:
        """Build an exact normalized identity without fuzzy semantic collapsing."""
        return (
            cls._text_key(query.query),
            query.language.casefold() if query.language else None,
            tuple(item.casefold() for item in query.geographic_scope),
            tuple(query.preferred_domains),
            tuple(query.excluded_domains),
        )

    @staticmethod
    def _text_key(value: str) -> str:
        return " ".join(value.split()).casefold()

    @staticmethod
    def _default_language(plan: CollectionPlan) -> tuple[str | None, tuple[str, ...]]:
        if not plan.search_strategy.languages:
            return None, ()
        value = plan.search_strategy.languages[0]
        try:
            return _LANGUAGE_ADAPTER.validate_python(value), ()
        except ValidationError:
            return None, (f"Ignored invalid search language from collection plan: {value!r}.",)
