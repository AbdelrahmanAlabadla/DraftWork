# DraftWork

DraftWork turns selected material from a PDF into an assessment that an educator can review, save, and export. The application supports Arabic and English, multiple exam versions, answer keys, and PDF and DOCX output.

An educator signs in, uploads a PDF or reopens a saved document, selects sections, and sets the question types, counts, and difficulty. DraftWork runs the job in the background and presents the accepted questions alongside any missing slots. The saved exam can be reopened and exported again.

## Architecture

```mermaid
flowchart LR
    Browser["Web app"] --> API["FastAPI"]
    Browser --> Clerk["Clerk"]
    API --> PG[("PostgreSQL")]
    API --> Redis["Redis job broker"]
    Redis --> Worker["Celery worker"]
    Worker --> PG
    API --> Files[("Persistent file storage")]
    Worker --> Files
    Worker --> Parse["LlamaParse"]
    Worker --> Embed["OpenRouter BGE-M3"]
    Worker --> Hosted["OpenAI and DeepSeek"]
    API --> Export["PDF and DOCX exporters"]
```

FastAPI serves the product and enforces account ownership, legal confirmations, and usage limits. Celery handles ingestion and exam generation away from the request lifecycle. PostgreSQL stores owned document records, ordered chunks, jobs, saved exams, and evaluation records. The current Docker deployment gives the API and worker access to the same persistent filesystem for PDFs, processed artifacts, and caches.

## Document ingestion and retrieval

1. The API checks PDF size and page count before submitting an authenticated upload for processing.
2. LlamaParse extracts document structure. Cleaning preserves meaningful text, mathematical notation, tables, and source references used by the chunker.
3. Semantic chunking builds parent sections and child chunks using multilingual BGE-M3 embeddings. OpenRouter runs the model. A local tokenizer measures each input, and oversized inputs are embedded in lossless segments whose vectors are combined.
4. The indexed structure and processed artifacts can be reused across sessions. When an exam is requested, the retrieval path loads the selected child chunks by ID and retains their source order.

This design keeps semantic similarity in document preparation and makes the exam's source selection reproducible.

## Assessment generation

The production Assessment Catalog compiles selected evidence into eligible tasks and variations. An assignment can carry an assessment operation, expected work, difficulty constraints, and supporting evidence. The planner allocates slots across question types and exam versions. A source shortage remains visible in the result rather than being filled with an unsupported question.

The LangGraph workflow generates structured candidates, then checks applicable dimensions such as grounding, answer correctness, task alignment, difficulty, and quantitative consistency. Duplicate detection covers questions within and across versions. Targeted repair attempts to preserve the assignment. Recovery can choose a supported replacement and send it through validation before assembly. Model routing selects OpenAI or DeepSeek by stage, question type, or domain. OpenRouter is used for embeddings.

The user-facing exam and answer key are available as PDF and DOCX. The rendering pipeline supports Arabic RTL layout, English LTR layout, tables, and mathematical notation where applicable.

## Account isolation and operations

Clerk establishes identity. The backend enforces account ownership for documents, jobs, and exams, and separately authorizes access to the evaluation dashboard. Account-owned documents remain available across sessions. Cleanup targets temporary and abandoned artifacts while preserving retained documents and the references used by saved exams.

The evaluation dashboard records job outcomes, slot-level validation and recovery, provider calls, tokens, and cost estimates. Alembic manages database migrations. GitHub Actions runs offline tests, migration and deployment smoke checks, and security scans. The current deployment target is a local Docker stack. Azure hosting remains planned and releases are manual.

## Measured results

| Benchmark | Recorded result |
|---|---|
| Four production exam jobs | **124 of 125** requested questions accepted, with **$0.61780** in recorded generation spend |
| Four-document embedding and child-chunking replay | **120.01 s** sequential to **26.93 s** concurrent, approximately **77.56% less elapsed time** and **4.46×** the measured speed |
| Replay compatibility | **220 of 220** saved child chunks reproduced in order. Both configurations billed **158,062 tokens** at **$0.00158062** |

The generation figures describe the recorded benchmark jobs. The embedding comparison used archived inputs and saved parent boundaries, with the tokenizer already loaded. It does not include parsing, title generation, or exam generation. Migrating off local GPU inference removed the CUDA requirement for the worker and introduced a hosted-service dependency on network availability, provider routing, and usage limits. See the [benchmark notes](docs/engineering/benchmark-summary.md) for the comparison conditions.

**Stack:** Python, FastAPI, LangGraph, PostgreSQL, Alembic, Redis, Celery, Clerk, LlamaParse, OpenAI, DeepSeek, OpenRouter, Playwright, python-docx, Docker, and GitHub Actions.
