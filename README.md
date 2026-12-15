## Retrieval and Response Generation

The system implements a backend-independent retrieval-augmented generation (RAG) pipeline using Amazon Bedrock and a common vector database interface.

### Retrieval Workflow

User Query → Titan Text Embeddings V2 → Vector Similarity Search → Context Construction → Amazon Nova Micro → Generated Response

The retrieval pipeline supports interchangeable vector database backends while maintaining consistent embedding models, similarity metrics, prompt construction, and response generation settings.

### RAG Configuration

| Parameter | Value |
|---|---|
| Query embedding model | amazon.titan-embed-text-v2:0 |
| Generation model | amazon.nova-micro-v1:0 |
| Embedding dimensions | 1,024 |
| Similarity metric | Cosine |
| Default top-k | 5 |
| Maximum context characters | 30,000 |
| Maximum generation tokens | 256 |
| Generation temperature | 0.0 |
| Available benchmark questions | 2,556 |

### End-to-End Integration Results

The complete RAG pipeline was successfully tested using an inference question from the MultiHop-RAG benchmark and the in-memory reference backend.

The generated response correctly identified the expected answer, Sam Bankman-Fried.

| Performance Metric | Observed Value |
|---|---:|
| Query embedding latency | 327.362 ms |
| Vector search latency | 134.564 ms |
| Total retrieval latency | 461.995 ms |
| Context construction latency | 0.034 ms |
| Response generation latency | 797.892 ms |
| End-to-end latency | 1,259.967 ms |
| Query embedding input tokens | 44 |
| Generation input tokens | 3,351 |
| Generation output tokens | 108 |

These results establish functional correctness of the RAG pipeline. Formal performance, retrieval accuracy, scalability, and cost comparisons will be conducted during subsequent experimental phases.

The in-memory reference backend is used for development and exact similarity-search validation rather than as an additional AWS database under evaluation.