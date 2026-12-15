## Monitoring and Observability

The system implements application-level performance instrumentation and structured JSON logging to support reproducible performance and cost analysis across vector database backends.

### Collected Metrics

- Query embedding latency
- Vector similarity search latency
- Total retrieval latency
- Context construction latency
- Response generation latency
- End-to-end RAG latency
- Query embedding token consumption
- Response generation input and output tokens
- Retrieved chunk count
- Vector database backend identification

### AWS Monitoring Integration

The monitoring implementation supports optional Amazon CloudWatch custom metric publishing and structured JSON logging.

Structured logging was successfully validated using the end-to-end RAG integration results.

### AWS Organizational Restrictions

During monitoring validation, the AWS organization's Service Control Policy explicitly denied the `cloudwatch:PutMetricData` operation.

Consequently, custom CloudWatch metric publishing remains disabled. The system instead preserves application-level performance measurements in structured JSON reports stored in Amazon S3.

This restriction affects custom CloudWatch visualization but does not prevent the collection or statistical analysis of the primary research metrics.

Existing AWS service-generated logs and metrics may be used where permitted.

### Experimental Measurement Strategy

Individual query measurements will be retained for subsequent calculation of mean latency, standard deviation, latency percentiles, throughput, retrieval accuracy, and estimated operational costs.

Monitoring API calls are excluded from measured RAG query latency.

Live X-Ray trace validation and RAG application distributed tracing remain outstanding and will be addressed where supported by the AWS environment.

This approach maintains consistent experimental measurements across ElastiCache Valkey, Aurora PostgreSQL with pgvector, and Amazon S3 Vectors while minimizing additional monitoring costs.