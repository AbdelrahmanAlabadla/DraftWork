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

When an educator submits an exam request, LangGraph coordinates the work from the selected source material to the saved exam and answer key.

<p align="center">
  <img src="docs/assets/readme/online-assessment-pipeline.png"
       alt="Online assessment pipeline showing planning, generation, validation, repair, rechecks, and final assembly"
       width="60%">
</p>

### Plan and generate

- **Source retrieval** loads the selected chunks and keeps their source references.
- **Catalog Compiler** identifies what the source can support and turns it into tasks with evidence, expected work, and difficulty guidance.
- **Planner** assigns a task to each requested question across exam versions. **Difficulty adjustment** helps adapt tasks when the source supports the requested level.
- **Generator** writes each question, its answer, and any options or worked solution required by the assignment.

### Check each question

| Validator | What it checks |
| --- | --- |
| Grounding | The question and answer are supported by the source. |
| Task alignment | The question asks students to do the work specified in its assignment. |
| Answer correctness | The answer is accurate and fits the question. |
| Difficulty | The question matches its assigned level. |
| Quantitative consistency | Equations, numerical values, and calculations agree where applicable. |
| Duplicate detection V2 | Questions are distinct within and across exam versions. |

### Fix problems and assemble the exam

The repair coordinator calls only the specialists needed for a flagged issue.

| Repair specialist | What it fixes |
| --- | --- |
| Task alignment | Brings the question back to the assigned objective. |
| Question | Fixes wording or the question format. |
| Options | Fixes choices or word-bank distractors. |
| Answer | Corrects the answer or answer key. |
| Solution | Fixes an explanation or worked calculation. |
| Difficulty | Adjusts the work needed to answer the question. |
| Duplicate | Revises or replaces a question that overlaps with another. |

Revalidation checks the revised candidate, including overlap when relevant. If repair cannot resolve the issue, **Recovery** tries a different supported task for the same slot. **Final assembly** saves the accepted questions and answer key and lists any slots that could not be filled.

### Model routing

DraftWork routes exam tasks to OpenAI or DeepSeek based on the stage, question type, or subject. OpenRouter runs BGE-M3 embeddings during document preparation.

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
