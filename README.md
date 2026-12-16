## Amazon S3 Vectors Backend

**Implementation status:** Complete — live integration validated.

### Deployment Configuration

| Parameter | Value |
|---|---|
| AWS region | us-east-2 (Ohio) |
| Vector bucket | cloud-rag-vector-bucket |
| Vector index | cloud-rag-vector-index |
| Index mode | ENHANCED |
| Embedding model | amazon.titan-embed-text-v2:0 |
| Embedding dimensions | 1024 |
| Vector data type | Float32 |
| Distance metric | Cosine |
| Encryption | SSE-S3 (AES256) |
| Non-filterable metadata | text, metadata_json |
| Insertion batch size | 100 |
| Generation model | amazon.nova-micro-v1:0 |

### Implementation

The Amazon S3 Vectors adapter implements the common vector database interface, supporting vector insertion, similarity search, deletion, paginated counting, metadata preservation, and cosine distance-to-similarity conversion.

The backend integrates with the existing RAG pipeline through the vector database factory without requiring changes to the query embedding, context construction, or response generation components.

### Validation Results

- Complete project unit tests: 38/38 passed.
- S3 Vectors adapter unit tests: 11/11 passed.
- Live API diagnostic operations: 6/6 passed.
- Corpus integration test: PASSED.
- End-to-end RAG integration test: PASSED.

### Corpus Ingestion Performance

| Metric | Result |
|---|---:|
| Corpus documents | 609 |
| Corpus vectors | 2,586 |
| Corpus loading duration | 47.641 seconds |
| Initial index count | 0 |
| Final index count | 2,586 |
| Successful insertion batches | 26 |
| Failed insertion batches | 0 |
| Total insertion duration | 11.175 seconds |
| Insertion throughput | 231.41 vectors/second |
| Top-5 search latency | 209.171 ms |
| Top-10 search latency | 67.888 ms |
| Reference agreement@5 | 100% |
| Reference agreement@10 | 100% |
| Self-query similarity score | 0.999971 |

### End-to-End RAG Integration

The end-to-end integration test used question index 0 from the MultiHop-RAG benchmark with top-k set to 5.

The generated response correctly identified the expected answer, Sam Bankman-Fried. All five retrieved chunk identifiers and their ranking matched the exact-search in-memory reference.

| Metric | Result |
|---|---:|
| Query embedding latency | 472.351 ms |
| Vector search latency | 373.801 ms |
| Total retrieval latency | 846.192 ms |
| Context construction latency | 0.024 ms |
| Generation latency | 1,135.193 ms |
| End-to-end latency | 1,981.441 ms |
| Query embedding input tokens | 44 |
| Generation input tokens | 3,351 |
| Generation output tokens | 223 |
| Generation total tokens | 3,574 |
| Retrieved chunks | 5 |
| Unique retrieved documents | 3 |
| Reference retrieval agreement | 100% |

### Regional Configuration Issue

Initial integration attempts targeted us-east-1 (N. Virginia), resulting in explicit AWS Organizations Service Control Policy denials.

The actual document bucket and vector index were located in us-east-2 (Ohio). A backend-specific region configuration was introduced, and both the S3 Vectors adapter and diagnostic script were corrected.

After the region correction, all six required API operations passed, the complete corpus was successfully indexed, and end-to-end RAG integration was validated.

### Experimental Reports

Reports are preserved in the project S3 document bucket:

- results/s3_vectors_integration.json
- results/s3_vectors_rag_integration.json

### Experimental Limitations

The reported measurements represent preliminary integration tests rather than formal benchmark results.

Retrieval agreement with the exact-search reference does not represent ground-truth evidence recall across the MultiHop-RAG benchmark. Repeated experiments, latency percentiles, throughput under concurrent workloads, retrieval accuracy, scalability, and cost analysis will be evaluated during subsequent project phases.