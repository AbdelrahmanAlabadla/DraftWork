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
    Worker --> Graph["LangGraph workflow"]
    Graph --> Hosted["OpenAI and DeepSeek"]
    API --> Export["PDF and DOCX exporters"]
```

FastAPI serves the product and enforces account ownership, legal confirmations, and usage limits. Celery handles ingestion and exam generation away from the request lifecycle. PostgreSQL stores owned document records, ordered chunks, jobs, saved exams, and evaluation records. The current Docker deployment gives the API and worker access to the same persistent filesystem for PDFs, processed artifacts, and caches.

## Document ingestion and retrieval

1. The API checks PDF size and page count before submitting an authenticated upload for processing.
2. LlamaParse extracts document structure. Cleaning preserves meaningful text, mathematical notation, tables, and source references used by the chunker.
3. Semantic chunking builds parent sections and child chunks using multilingual BGE-M3 embeddings. OpenRouter runs the model. A local tokenizer measures each input, and oversized inputs are embedded in lossless segments whose vectors are combined.
4. The indexed structure and processed artifacts can be reused across sessions. When an exam is requested, the retrieval path loads the selected child chunks by ID and retains their source order.

This design keeps semantic similarity in document preparation and makes the exam's source selection reproducible.

## Online assessment generation pipeline

The online pipeline starts when an educator submits an assessment configuration. LangGraph coordinates the agents and processing stages responsible for compiling source evidence, planning assignments, generating questions, validating candidates, and recovering failed slots.

```mermaid
flowchart TD
    Input["Assessment configuration"] --> Retrieval["Source retrieval"]
    Retrieval --> Catalog["Assessment Catalog"]
    Catalog --> Planner["Planner agent"]
    Planner --> Difficulty["Difficulty adjustment"]
    Difficulty --> Generator["Generation agent"]
    Generator --> Validators["Validation agents"]
    Validators --> Decision{"Validation passed?"}
    Decision -->|Yes| Duplicate["Duplicate detection V2"]
    Decision -->|No| Repair["Repair agent"]
    Duplicate --> Unique{"Unique question?"}
    Unique -->|Yes| Accepted["Accepted questions"]
    Unique -->|No| Repair
    Repair --> Revalidation["Revalidation"]
    Revalidation --> RepairResult{"Repair successful?"}
    RepairResult -->|Yes| Duplicate
    RepairResult -->|No| Recovery["Recovery agent"]
    Recovery --> Replacement{"Supported replacement?"}
    Replacement -->|Yes| Generator
    Replacement -->|No| Missing["Unfulfilled slots"]
    Accepted --> Assembly["Exam and answer key assembly"]
    Missing --> Assembly
    Assembly --> Storage[("Saved assessment")]
    Storage --> Export["PDF and DOCX export"]
```

### Pipeline stages

| Stage | Responsibility |
|---|---|
| Source retrieval | Loads selected child chunks and preserves their source references and order. |
| Assessment Catalog | Compiles source evidence into eligible assessment tasks, supported variations, expected work, and difficulty constraints. |
| Planner agent | Allocates assignments across question types, requested counts, and exam versions using the available Catalog tasks. |
| Difficulty adjustment | Adjusts assessment requirements according to the requested difficulty and the capabilities of the available source material. |
| Generation agent | Produces structured questions and answer keys from assigned tasks and supporting evidence. |
| Validation agents | Evaluate generated candidates against applicable quality and correctness requirements. |
| Duplicate detection V2 | Identifies repeated or substantially equivalent questions within and across exam versions. |
| Repair agent | Attempts to correct identified defects while preserving the original assignment and supporting evidence. |
| Recovery agent | Selects an alternative supported assignment when the original question cannot be repaired successfully. |
| Revalidation | Checks repaired and recovered candidates before they can be accepted. |
| Assembly | Organizes accepted questions, answer keys, exam versions, and unfulfilled slots into the final assessment. |

### Validation agents

The validation stage separates different assessment requirements rather than relying on a single general-purpose quality check.

| Validator | Responsibility |
|---|---|
| Grounding | Checks whether the question and its answer are supported by the selected source evidence. |
| Answer correctness | Evaluates whether the expected answer is accurate and consistent with the question. |
| Task alignment | Checks whether the generated question satisfies the assigned assessment operation and expected work. |
| Difficulty | Evaluates whether the question matches its assigned difficulty requirements. |
| Quantitative consistency | Checks mathematical calculations, equations, numerical answers, and related reasoning where applicable. |

Validation results determine whether a candidate proceeds to duplicate detection, targeted repair, or recovery. Repaired and recovered candidates must pass the applicable checks before assembly.

A source shortage remains visible in the result rather than being filled with an unsupported question.

### Model routing

The workflow selects OpenAI or DeepSeek according to the processing stage, question type, or subject domain. Assessment compilation, planning, generation, validation, duplicate detection, and repair can use different models according to their requirements.

OpenRouter is used for BGE-M3 embeddings during document preparation. Embedding inference remains separate from the assessment generation workflow.

## Assessment output

The user-facing exam and answer key are available as PDF and DOCX. The rendering pipeline supports Arabic RTL layout, English LTR layout, tables, and mathematical notation where applicable.

Saved assessments retain their accepted questions, answer keys, and source references. Educators can reopen and export an existing assessment without repeating document ingestion or question generation.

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
