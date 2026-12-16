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

# Event-driven ingestion configuration
INGESTION_EVENT_RULE_NAME = "cloud-rag-document-ingestion-rule"
INGESTION_METHOD = "s3_eventbridge"

BULK_INGESTION_BATCH_SIZE = 5
INGESTION_POLL_INTERVAL = 5
INGESTION_BATCH_TIMEOUT = 600

# Dataset configuration
DATASET_NAME = "MultiHop-RAG"
DATASET_DOCUMENT_COUNT = 609
DATASET_VECTOR_COUNT = 2586
DATASET_TOTAL_INPUT_TOKENS = 1556158

DATASET_STATISTICS_KEY = "results/dataset_statistics.json"

# Benchmark configuration
BENCHMARK_TOP_K_VALUES = [5, 10]
BENCHMARK_CONCURRENCY_LEVELS = [1, 5, 10, 25, 50, 100]
BENCHMARK_REPETITIONS = 3

# Vector database configuration
DEFAULT_VECTOR_BACKEND = "in_memory"

VECTOR_DATABASE_BACKENDS = [
    "valkey",
    "pgvector",
    "s3_vectors"
]

VECTOR_DATA_TYPE = "float32"
VECTOR_UPSERT_BATCH_SIZE = 100

# RAG retrieval configuration
DEFAULT_TOP_K = 5
MAX_CONTEXT_CHARACTERS = 30000

# Response generation configuration
GENERATION_MODEL_ID = "amazon.nova-micro-v1:0"
GENERATION_MAX_TOKENS = 256
GENERATION_TEMPERATURE = 0.0

# Monitoring configuration
CLOUDWATCH_NAMESPACE = "CloudRAG/VectorDBComparison"

ENABLE_CLOUDWATCH_METRICS = False

MONITORING_LOG_LEVEL = "INFO"

MONITORING_LOG_RETENTION_DAYS = 7

ENABLE_CLOUDWATCH_METRICS = False

# Amazon S3 Vectors configuration
S3_VECTOR_BUCKET = "cloud-rag-vector-bucket"

S3_VECTOR_INDEX = "cloud-rag-vector-index"

S3_VECTOR_DISTANCE_METRIC = "cosine"

S3_VECTOR_BATCH_SIZE = 100

S3_VECTOR_MAX_TOP_K = 30

S3_VECTOR_REGION = "us-east-2"

S3_VECTOR_INDEX_MODE = "ENHANCED"

# Backend deployment status
BACKEND_DEPLOYMENT_STATUS = {
    "in_memory": "validated",
    "s3_vectors": "validated",
    "valkey": "pending",
    "pgvector": "pending"
}