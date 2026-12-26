# Extraction Data Contracts

This layer defines the typed boundary for a future Extraction Agent. It performs no network
access, LLM call, document read, chunking, extraction, or business validation.

## Contract relationships

```text
CollectionSession ID + DatasetSchema + DocumentReference
                         │
                         ▼
                  ExtractionRequest
                         │
                         ▼
                    ExtractionTask
                         │
          ┌──────────────┴──────────────┐
          ▼                             ▼
     DocumentChunk                 ExtractedRecord
                                      │
                         ┌────────────┴────────────┐
                         ▼                         ▼
                  ExtractedField               FieldEvidence
```

`DatasetSchema` from the Planning Agent is the only schema source of truth. `ExtractedRecord`
rejects unknown fields, duplicate fields, entity mismatches and values incompatible with declared
types. It remains a structural candidate: the future Validation Engine will decide whether a
record is acceptable for the final dataset.

## Missing and ambiguous values

`MISSING` has no value or evidence. An explicit nullable value is represented by
`status=EXTRACTED`, `value=null`, and `explicit_null=true`. Zero, `false`, and an empty candidate
set are not treated as missing. `AMBIGUOUS` and `CONFLICTING` fields must carry candidate values.

## Provenance and evidence

Evidence retains an opaque `DocumentReference`, an optional chunk identifier, a bounded quote, a
source identifier and a half-open location. Offsets use Unicode code points and are expressed as
`[start_offset, end_offset)`. Evidence is `PROPOSED` by default; the contracts do not verify it
against storage. A record only accepts evidence pointing to one of its document references.

## Results and statistics

`ExtractionTaskResult.records` is the canonical record storage. `ExtractionResult.records` is a
computed view and is deliberately omitted from serialized JSON to avoid duplicating records in
LangGraph state or persistence. Task and global statistics are reconciled by Pydantic validators.

Example:

```json
{
  "field_name": "founded_year",
  "value": 1990,
  "status": "extracted",
  "strategy": "deterministic",
  "confidence": null,
  "evidence": []
}
```

Confidence is optional and bounded to `[0, 1]`; it is an extractor declaration, not a calibrated
probability. Errors are sanitized metadata and never contain document contents or credentials.

The Document Reader, chunking engine, extraction strategies, proof verification, Validation Engine
and Dataset Builder remain future components.
