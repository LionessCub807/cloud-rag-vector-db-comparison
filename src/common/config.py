import os

AWS_REGION = "us-east-1"

DOCUMENT_BUCKET = os.getenv(
    "DOCUMENT_BUCKET",
    "cloud-rag-documents"
)

DOCUMENT_PREFIX = "documents/"
CHUNK_PREFIX = "chunks/"
EMBEDDING_PREFIX = "embeddings/"
BENCHMARK_PREFIX = "benchmark/"
RESULTS_PREFIX = "results/"

EMBEDDING_MODEL_ID = "amazon.titan-embed-text-v2:0"
GENERATION_MODEL_ID = "amazon.nova-lite-v1:0"

EMBEDDING_DIMENSIONS = 1024

CHUNK_SIZE = 512
CHUNK_OVERLAP = 64

TOP_K = 10
SIMILARITY_METRIC = "cosine"
CHUNK_UNIT = "words"
NORMALIZE_EMBEDDINGS = True
INGESTION_STATE_MACHINE_NAME = (
    "cloud-rag-ingestion-workflow"
)