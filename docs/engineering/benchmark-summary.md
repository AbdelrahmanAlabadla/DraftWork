# DraftWork benchmark notes

## Production exam generation

Four production jobs on physics, mathematics, Globalization, and a fourth archived document delivered 124 of 125 requested slots with recorded provider usage of $0.61780. This is the final acceptance result for those jobs. It excludes ingestion and hosting. The Globalization replay used Hard difficulty, and cache usage differed among jobs, so the total is a record of that run set and is not a standardized cost estimate.

## Embedding concurrency

The OpenRouter BGE-M3 comparison replayed the same archived source paragraphs and parent structures on four documents. Both configurations retained full-text input handling and used 64 texts per request. The sequential baseline took 120.01 seconds. With up to 20 concurrent requests per worker process, the same replay took 26.93 seconds. The decrease was approximately 77.56%, or 4.46× measured speed. Both produced all 220 saved child chunks in order and billed 158,062 tokens at $0.00158062. These were single-pass measurements with warmed tokenization and normal provider routing. Fresh parent-boundary decisions, parser latency, and generation costs were outside the replay.

The final Mathematics-only comparison kept 64/20. It took 8.20 seconds versus 9.16 seconds at 32/40. Both produced all 103 saved child chunks in order and billed 54,170 tokens at $0.00054170. The configurations used 28 and 55 requests respectively, without recorded request errors or retries.
