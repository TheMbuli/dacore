"""In-memory source registry operations stored entirely in workflow state."""

from dataclasses import dataclass

from agentic_scraper.models.discovery import DiscoveredSource
from agentic_scraper.models.source_evaluation import EvaluatedSource
from agentic_scraper.models.source_processing import SourceCandidate


@dataclass(frozen=True, slots=True)
class RegistryUpdate:
    """Candidate merge outcome for one discovery iteration."""

    candidates: tuple[SourceCandidate, ...]
    candidates_to_evaluate: tuple[SourceCandidate, ...]
    new_source_count: int
    duplicate_count: int


class SourceRegistry:
    """Merge source occurrences, retain assessments, and build ranked output."""

    def merge_candidates(
        self,
        existing: tuple[SourceCandidate, ...],
        incoming: tuple[SourceCandidate, ...],
        *,
        max_candidates: int,
    ) -> RegistryUpdate:
        """Merge normalized candidates and reevaluate only new or enriched entries."""
        by_url = {str(item.normalized_url): item for item in existing}
        evaluate: list[SourceCandidate] = []
        new_count = 0
        duplicates = 0
        for candidate in incoming:
            key = str(candidate.normalized_url)
            current = by_url.get(key)
            if current is None:
                if len(by_url) >= max_candidates:
                    continue
                by_url[key] = candidate
                evaluate.append(candidate)
                new_count += 1
                continue
            known_ids = {entry.result_id for entry in current.provenance}
            additions = tuple(
                entry for entry in candidate.provenance if entry.result_id not in known_ids
            )
            duplicates += len(candidate.provenance)
            if not additions:
                continue
            merged = current.model_copy(
                update={
                    "provenance": (*current.provenance, *additions),
                    "discovered_at": min(current.discovered_at, candidate.discovered_at),
                    "description": current.description or candidate.description,
                }
            )
            by_url[key] = merged
            evaluate.append(merged)
        candidates = tuple(sorted(by_url.values(), key=lambda item: str(item.normalized_url)))
        return RegistryUpdate(candidates, tuple(evaluate), new_count, duplicates)

    @staticmethod
    def merge_evaluations(
        existing: tuple[EvaluatedSource, ...],
        incoming: tuple[EvaluatedSource, ...],
    ) -> tuple[EvaluatedSource, ...]:
        """Replace changed assessments and maintain one coherent global ranking."""
        by_id = {item.candidate.source_id: item for item in existing}
        by_id.update({item.candidate.source_id: item for item in incoming})
        ordered = sorted(
            by_id.values(),
            key=lambda item: (
                -(item.overall_score if item.overall_score is not None else -1.0),
                str(item.candidate.normalized_url),
            ),
        )
        return tuple(
            item.model_copy(update={"rank": rank}) for rank, item in enumerate(ordered, start=1)
        )

    @staticmethod
    def discovered_sources(evaluated: tuple[EvaluatedSource, ...]) -> tuple[DiscoveredSource, ...]:
        """Translate ranked evaluations to the public discovery contract."""
        return tuple(
            DiscoveredSource(
                source_id=item.candidate.source_id,
                url=item.candidate.url,
                canonical_url=item.candidate.normalized_url,
                title=item.candidate.title,
                description=item.candidate.description,
                source_type=item.candidate.classification.source_type,
                discovery_queries=tuple(
                    dict.fromkeys(entry.query_id for entry in item.candidate.provenance)
                ),
                search_result_ids=tuple(
                    dict.fromkeys(entry.result_id for entry in item.candidate.provenance)
                ),
                assessment=item.assessment,
                priority=item.priority,
                discovered_at=item.candidate.discovered_at,
            )
            for item in evaluated
        )
