from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from app import config
from app.language import detect_language
from app.logging_conf import get_logger, set_request_id
from app.offline.chunk_report import save_chunk_report
from app.offline.cleaner import clean_pages
from app.offline.dump_outputs import save_chunk_dump, save_parse_dump
from app.offline.parser import LlamaParser
from app.offline.parser_items import item_text, page_items
from app.offline.processed_cache import (
    file_sha256,
    load_processed_document,
    materialize_for_document,
    processing_versions,
    processed_document_key,
    save_processed_document,
)
from app.offline.semantic_chunker import (
    build_semantic_structure,
    verify_chunk_invariants,
)
from app.offline.structure_store import build_structure_payload, save_structure
from app.offline.chunk_store import ChunkStore

logger = get_logger("PIPELINE")


class PipelineError(RuntimeError):
    pass


class PipelineCancelled(PipelineError):
    pass


class SourceIntegrityError(PipelineError):
    """The chunker could not represent all required source material."""


def run_pipeline(
    file_path: str | Path,
    document_id: str,
    *,
    session_id: str | None = None,
    job_id: str | None = None,
    claim_generation: int | None = None,
    on_stage: Callable[[str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    file_sha256_value: str | None = None,
) -> dict[str, Any]:
    """Execute PDF parsing, cleaning, chunking, and PostgreSQL persistence."""
    set_request_id(document_id)
    path = Path(file_path)
    if not path.exists():
        raise PipelineError(f"File not found: {path}")

    t_pipeline = time.perf_counter()
    timings: dict[str, float] = {}
    content_sha256 = (file_sha256_value or file_sha256(path)).lower()
    processed_key = processed_document_key(content_sha256)
    logger.info("=" * 70)
    logger.info("OFFLINE PIPELINE STARTED | document_id=%s | file=%s", document_id, path.name)

    def checkpoint(stage: str | None = None) -> None:
        if is_cancelled and is_cancelled():
            raise PipelineCancelled("Document processing was cancelled")
        if stage and on_stage:
            on_stage(stage)

    cached = load_processed_document(content_sha256)
    if cached is not None:
        checkpoint()
        compatibility_key = processed_key
        processed_key = cached.get("processed_document_key") or processed_key
        t0 = time.perf_counter()
        chunks = materialize_for_document(cached["structure"], document_id)
        children = chunks.get("children") or []
        parents = chunks.get("parents") or []
        chunks_stored = ChunkStore().replace_document(
            chunks, document_id=document_id, session_id=session_id, job_id=job_id,
            claim_generation=claim_generation,
            processed_document_key=processed_key,
            processing_versions=cached.get("processing_versions") or {},
        )
        structures_path = save_structure(document_id, chunks)
        timings["cache_restore"] = time.perf_counter() - t0
        metadata = dict(cached.get("metadata") or {})
        total = time.perf_counter() - t_pipeline
        return {
            "document_id": document_id,
            "filename": path.name,
            "file_sha256": content_sha256,
            "processed_document_key": processed_key,
            "offline_compatibility_key": compatibility_key,
            "processing_versions": cached.get("processing_versions") or {},
            "processed_cache_hit": True,
            "total_pages": int(metadata.get("total_pages") or 0),
            "total_parents": len(parents),
            "total_children": len(children),
            "chunks_stored": chunks_stored,
            "document_language": metadata.get("document_language") or "en",
            "domain_type": metadata.get("domain_type") or "",
            "subject": metadata.get("subject") or "",
            "structure_file": str(structures_path),
            "structure_data": chunks,
            "chunk_report_file": "",
            "chunk_dump_file": "",
            "timings": {k: round(v, 3) for k, v in timings.items()},
            "total_time": round(total, 3),
        }

    try:
        # --- Stage 1: Parse ---------------------------------------------------
        checkpoint("extracting")
        t0 = time.perf_counter()
        raw_pages = LlamaParser().parse(path)
        timings["parsing"] = time.perf_counter() - t0
        checkpoint()

        # --- Stage 1a: Exact raw parse dump (for inspection) -----------------
        t0 = time.perf_counter()
        if config.SENSITIVE_DIAGNOSTICS:
            save_parse_dump(document_id, raw_pages)
        timings["parse_dump"] = time.perf_counter() - t0

        # --- Stage 2: Clean & normalize for chunk generation ------------------
        t0 = time.perf_counter()
        pages = (clean_pages(raw_pages, defer_notices=True) if config.V3_OFFLINE_ENABLED
                 else clean_pages(raw_pages))
        timings["cleaning"] = time.perf_counter() - t0
        if not pages:
            raise PipelineError("Cleaning removed all content")

        checkpoint("detecting_language")
        sample_parts: list[str] = []
        sample_length = 0
        for page in pages:
            for item in page_items(page):
                text = item_text(item)
                if not text:
                    continue
                remaining = 20000 - sample_length
                if remaining <= 0:
                    break
                sample_parts.append(text[:remaining])
                sample_length += min(len(text), remaining)
            if sample_length >= 20000:
                break
        document_language = detect_language(" ".join(sample_parts))
        checkpoint()

        # --- Stage 3: Semantic structure generation (parents + children) ----
        t0 = time.perf_counter()
        if config.V3_OFFLINE_ENABLED:
            from app.offline.v3.pipeline import build_structure
            chunks = build_structure(pages, document_id, document_language=document_language,
                                     checkpoint=checkpoint)
        else:
            chunks = build_semantic_structure(
                pages,
                document_id,
                document_language=document_language,
                on_stage=on_stage,
                is_cancelled=is_cancelled,
            )
        timings["chunking"] = time.perf_counter() - t0
        parents = chunks["parents"]
        children = chunks["children"]
        if not children:
            raise PipelineError("Chunking produced no children")

        logger.info(
            "CHUNK SUMMARY | document_id=%s | parent_chunks=%d | child_chunks=%d",
            document_id,
            len(parents),
            len(children),
        )

        # --- Stage 3a: Overlap invariant spot-check ---------------------------
        t0 = time.perf_counter()
        warnings = [] if chunks.get("hierarchy_version") == 3 else verify_chunk_invariants(chunks)
        timings["overlap_check"] = time.perf_counter() - t0
        if warnings:
            logger.warning(
                "Chunk invariants violated | document_id=%s | warnings=%d",
                document_id,
                len(warnings),
            )
            for warning in warnings:
                logger.warning("  - %s", warning)
            fatal = [warning for warning in warnings if warning.startswith("FATAL ")]
            if fatal:
                raise SourceIntegrityError(
                    "Processed document failed source-integrity recovery; existing stored data was retained"
                )
        else:
            logger.info("Chunk invariants OK | document_id=%s", document_id)

        # --- Stage 3b: Chunking evaluation report ----------------------------
        t0 = time.perf_counter()
        chunk_report_path = save_chunk_report(document_id, chunks) if config.SENSITIVE_DIAGNOSTICS else ""
        timings["chunk_report"] = time.perf_counter() - t0

        # --- Stage 3c: Chunking dump copy (for inspection) --------------------
        t0 = time.perf_counter()
        chunk_dump_path = save_chunk_dump(document_id, chunk_report_path) if chunk_report_path else ""
        timings["chunk_dump"] = time.perf_counter() - t0

        if chunks.get("hierarchy_version") == 3:
            build_structure_payload(document_id, chunks)

        save_processed_document(
            content_sha256,
            structure=chunks,
            metadata={
                "total_pages": len(pages),
                "document_language": document_language,
                "domain_type": chunks["domain_type"],
                "subject": chunks["subject"],
            },
        )

        # --- Stage 4: Store parent and child chunks in PostgreSQL ------------
        t0 = time.perf_counter()
        checkpoint()
        chunks_stored = ChunkStore().replace_document(
            chunks, document_id=document_id, session_id=session_id, job_id=job_id,
            claim_generation=claim_generation,
            processed_document_key=processed_key,
            processing_versions=processing_versions(),
        )
        checkpoint()
        timings["postgres_chunk_store"] = time.perf_counter() - t0

        # --- Stage 6: Persist parent structure (sections) to JSON ------------
        t0 = time.perf_counter()
        structures_path = save_structure(document_id, chunks)
        timings["structure_save"] = time.perf_counter() - t0

    except Exception as exc:
        total = time.perf_counter() - t_pipeline
        logger.error(
            "OFFLINE PIPELINE FAILED | document_id=%s | stage_elapsed=%.2fs | exc=%s: %s",
            document_id,
            total,
            type(exc).__name__,
            exc,
            exc_info=True,
        )
        if isinstance(exc, PipelineError):
            raise
        raise PipelineError(str(exc)) from exc

    total = time.perf_counter() - t_pipeline
    summary = {
        "document_id": document_id,
        "filename": path.name,
        "file_sha256": content_sha256,
        "processed_document_key": processed_key,
        "processed_cache_hit": False,
        "total_pages": len(pages),
        "total_parents": len(parents),
        "total_children": len(children),
            "chunks_stored": chunks_stored,
        "document_language": document_language,
        "domain_type": chunks["domain_type"],
        "subject": chunks["subject"],
        "structure_file": str(structures_path),
        "structure_data": chunks,
        "chunk_report_file": str(chunk_report_path),
        "chunk_dump_file": str(chunk_dump_path),
        "timings": {k: round(v, 3) for k, v in timings.items()},
        "total_time": round(total, 3),
    }

    if chunks.get("hierarchy_version") == 3:
        trace = chunks.get("v3_timing") or {}
        summary["offline_engine"] = "v3"
        summary["v3_timing"] = {
            key: trace[key] for key in ("stages", "peak_concurrency", "peak_in_flight_dispatches")
            if key in trace
        }
    logger.info("=" * 70)
    logger.info("PIPELINE SUMMARY | document_id=%s", document_id)
    logger.info("Upload ............ %-8s", "n/a")
    logger.info("Parsing ........... %.3f sec", timings.get("parsing", 0))
    logger.info("Cleaning .......... %.3f sec", timings.get("cleaning", 0))
    logger.info("Chunking .......... %.3f sec", timings.get("chunking", 0))
    logger.info("Overlap Check ..... %.3f sec", timings.get("overlap_check", 0))
    logger.info("Chunk Report ...... %.3f sec", timings.get("chunk_report", 0))
    logger.info("PostgreSQL Chunks . %.3f sec", timings.get("postgres_chunk_store", 0))
    logger.info("Structure Save .... %.3f sec", timings.get("structure_save", 0))
    logger.info("Total Pipeline .... %.3f sec", total)
    logger.info(
        "pages=%d | parents=%d | children=%d | chunks_stored=%d | status=SUCCESS",
        len(pages),
        len(parents),
        len(children),
        chunks_stored,
    )
    logger.info("=" * 70)
    return summary
