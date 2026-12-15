## Document Ingestion

The system implements an event-driven document ingestion pipeline using Amazon S3, Amazon EventBridge, AWS Step Functions, AWS Lambda, and Amazon Bedrock.

### Dataset Characteristics

| Parameter | Value |
|---|---:|
| Dataset | MultiHop-RAG |
| Documents | 609 |
| Generated vectors | 2,586 |
| Embedding dimensions | 1,024 |
| Chunk size | 512 words |
| Chunk overlap | 64 words |
| Total embedding input tokens | 1,556,158 |
| Raw float32 vector storage | 10.102 MiB |
| Embedding JSON storage | 64.489 MiB |

### Ingestion Architecture

Amazon S3 → EventBridge → Step Functions → Document Chunking Lambda → Embedding Generation Lambda → Amazon S3

The system uses Amazon Titan Text Embeddings V2 to generate normalized, 1,024-dimensional embeddings. Generated embeddings are persisted in S3 and reused across all vector database backends to ensure consistent experimental conditions.

### Bulk Ingestion Results

The event-driven ingestion implementation successfully processed 606 remaining documents in three runs, following the initial ingestion of three development test documents.

| Documents | Successful | Failed | Duration (seconds) |
|---:|---:|---:|---:|
| 5 | 5 | 0 | 5.48 |
| 100 | 100 | 0 | 110.94 |
| 501 | 501 | 0 | 571.67 |

All 609 documents were successfully processed, and the resulting embedding artifacts passed document ID, chunk count, and embedding dimension validation.

The observed ingestion durations include EventBridge delivery and S3 completion polling delays.

### Vector Database Backends

The following backends will be evaluated using identical corpus embeddings:

- Amazon ElastiCache for Valkey
- Amazon Aurora PostgreSQL with pgvector
- Amazon S3 Vectors