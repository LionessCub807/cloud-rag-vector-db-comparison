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

# Amazon ElastiCache for Valkey configuration
VALKEY_REGION = "us-east-2"
VALKEY_CLUSTER_NAME = "cloud-rag-valkey"
VALKEY_ENGINE_VERSION = "8.2"
VALKEY_NODE_TYPE = "cache.t4g.small"
VALKEY_AVAILABILITY_ZONE = "us-east-2c"

VALKEY_PORT = 6379
VALKEY_SSL = True
VALKEY_CONNECT_TIMEOUT = 5
VALKEY_SOCKET_TIMEOUT = 10

VALKEY_INDEX_NAME = "cloud-rag-vector-index"
VALKEY_KEY_PREFIX = "chunk:"
VALKEY_VECTOR_FIELD = "embedding"
VALKEY_INDEX_ALGORITHM = "HNSW"
VALKEY_DISTANCE_METRIC = "COSINE"
VALKEY_VECTOR_DATA_TYPE = "FLOAT32"

VALKEY_HNSW_M = 16
VALKEY_HNSW_EF_CONSTRUCTION = 200
VALKEY_HNSW_EF_RUNTIME = 100

VALKEY_BATCH_SIZE = 100
VALKEY_MAX_TOP_K = 128
VALKEY_RESERVED_MEMORY_PERCENT = 30
VALKEY_MAXMEMORY_POLICY = "noeviction"

# Aurora PostgreSQL / pgvector configuration

PGVECTOR_REGION = "us-east-2"
PGVECTOR_CLUSTER_NAME = "cloud-rag-aurora"
PGVECTOR_ENGINE_VERSION = "16.15"
PGVECTOR_EXTENSION_VERSION = "0.8.2"
PGVECTOR_INSTANCE_CLASS = "db.serverless"
PGVECTOR_AVAILABILITY_ZONE = "us-east-2c"

PGVECTOR_MIN_ACU = 0
PGVECTOR_MAX_ACU = 2
PGVECTOR_AUTO_PAUSE_SECONDS = 300

PGVECTOR_DATABASE = "cloudrag"
PGVECTOR_PORT = 5432
PGVECTOR_SSL_MODE = "verify-full"
PGVECTOR_CONNECT_TIMEOUT = 60

PGVECTOR_TABLE_NAME = "rag_chunks"
PGVECTOR_INDEX_NAME = "rag_chunks_embedding_hnsw_idx"

PGVECTOR_INDEX_ALGORITHM = "HNSW"
PGVECTOR_DISTANCE_METRIC = "cosine"
PGVECTOR_DATA_TYPE = "float32"

PGVECTOR_HNSW_M = 16
PGVECTOR_HNSW_EF_CONSTRUCTION = 200
PGVECTOR_HNSW_EF_SEARCH = 100

PGVECTOR_BATCH_SIZE = 100

# Benchmark dataset and evidence mapping
BENCHMARK_DATASET_KEY = "benchmark/MultiHopRAG.json"
BENCHMARK_DATASET_REGION = "us-east-2"

BENCHMARK_RANDOM_SEED = 42
BENCHMARK_QUESTIONS_PER_TYPE = 50

BENCHMARK_QUESTION_TYPES = [
    "comparison_query",
    "inference_query",
    "temporal_query",
    "null_query"
]

BENCHMARK_EVIDENCE_MAPPING_KEY = (
    "results/benchmark_evidence_mapping.json"
)

BENCHMARK_EVIDENCE_MAPPING_METHOD = "exact_url"
BENCHMARK_RECALL_LEVEL = "document"

# Benchmark workload
BENCHMARK_WORKLOAD_KEY = "results/benchmark_workload.json"
BENCHMARK_EXPECTED_QUESTION_COUNT = 2556
BENCHMARK_EXPECTED_WORKLOAD_SIZE = 200
BENCHMARK_SAMPLING_METHOD = "stratified_random"

# Benchmark query embedding cache
BENCHMARK_QUERY_EMBEDDINGS_KEY = (
    "results/benchmark_query_embeddings.json"
)

# Benchmark execution
BENCHMARK_WARMUP_QUERIES = 5
BENCHMARK_RAG_QUESTIONS_PER_TYPE = 10
BENCHMARK_RESULTS_PREFIX = "results/benchmarks/"