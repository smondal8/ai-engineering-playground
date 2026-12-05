"""Curated 18-document sample knowledge base for Semantic Search and RAG experiments."""

SAMPLE_DOCUMENTS: list[dict[str, str]] = [
    {
        "doc_id": "doc-01",
        "title": "Stateless Authentication with JWT",
        "category": "Security",
        "content": (
            "JSON Web Tokens (JWT) allow backend APIs to verify user identity without storing "
            "session state in server memory. After login, the server signs a compact token "
            "containing claims such as subject, roles, and expiration timestamp. Clients send "
            "the token in the Authorization Bearer header on subsequent HTTP requests."
        ),
    },
    {
        "doc_id": "doc-02",
        "title": "Spring Boot Dependency Injection and IoC",
        "category": "Backend",
        "content": (
            "Spring Boot uses an Inversion of Control container to manage application beans. "
            "Classes annotated with @Service, @Repository, or @RestController are automatically "
            "wired via constructor injection, improving testability and decoupling components."
        ),
    },
    {
        "doc_id": "doc-03",
        "title": "FastAPI Automatic Validation with Pydantic",
        "category": "Backend",
        "content": (
            "FastAPI validates incoming JSON payloads and query parameters at runtime using "
            "Python type hints and Pydantic models. Invalid inputs automatically return HTTP 422 "
            "validation details, and OpenAPI Swagger documentation is generated from schemas."
        ),
    },
    {
        "doc_id": "doc-04",
        "title": "Angular Signals and Reactive State",
        "category": "Frontend",
        "content": (
            "Angular applications manage asynchronous HTTP calls with RxJS Observables and "
            "fine-grained UI reactivity with Signals. Injecting HttpClient services keeps "
            "API integration separate from presentation components."
        ),
    },
    {
        "doc_id": "doc-05",
        "title": "Database B-Tree Indexing for Query Speed",
        "category": "Databases",
        "content": (
            "When relational tables grow to millions of rows, full table scans cause severe "
            "latency spikes. Creating B-Tree indexes on frequently filtered foreign keys and "
            "timestamp columns reduces lookup complexity from linear O(N) to logarithmic O(log N)."
        ),
    },
    {
        "doc_id": "doc-06",
        "title": "Vector Databases and Approximate Nearest Neighbors",
        "category": "AI Engineering",
        "content": (
            "Vector databases such as pgvector, Qdrant, and Pinecone store high-dimensional "
            "dense embeddings alongside metadata. Algorithms like HNSW build navigable graphs "
            "so top-K similarity queries run in milliseconds across millions of vectors."
        ),
    },
    {
        "doc_id": "doc-07",
        "title": "API Rate Limiting with Token Bucket",
        "category": "Architecture",
        "content": (
            "To prevent traffic spikes or abusive clients from overwhelming downstream services, "
            "API gateways enforce throttling using token-bucket or sliding-window algorithms. "
            "Excess requests receive HTTP 429 Too Many Requests with a Retry-After header."
        ),
    },
    {
        "doc_id": "doc-08",
        "title": "Redis Caching and Cache-Aside Pattern",
        "category": "Architecture",
        "content": (
            "In-memory key-value stores like Redis reduce database load by serving hot reads "
            "in sub-millisecond time. With the cache-aside pattern, the application checks Redis "
            "first, falls back to the primary database on a miss, and writes the result with a TTL."
        ),
    },
    {
        "doc_id": "doc-09",
        "title": "Subword Tokenization with BPE",
        "category": "AI Engineering",
        "content": (
            "Large Language Models convert raw text into integer token IDs using Byte-Pair "
            "Encoding. Common words remain single tokens while rare words, identifiers, and "
            "non-ASCII characters split into frequent subword units."
        ),
    },
    {
        "doc_id": "doc-10",
        "title": "Dense Text Embeddings and Cosine Similarity",
        "category": "AI Engineering",
        "content": (
            "Embedding models map sentences into fixed-length numerical vectors where direction "
            "captures semantic meaning. Cosine similarity measures the angle between two vectors, "
            "scoring near 1.0 for paraphrases even when they share few exact words."
        ),
    },
    {
        "doc_id": "doc-11",
        "title": "Document Chunking Strategies for RAG",
        "category": "AI Engineering",
        "content": (
            "Long PDFs exceed embedding model token limits and dilute vector specificity. "
            "Splitting documents into overlapping chunks preserves boundary context while keeping "
            "each passage focused enough for accurate vector retrieval."
        ),
    },
    {
        "doc_id": "doc-12",
        "title": "Retrieval-Augmented Generation (RAG) Grounding",
        "category": "AI Engineering",
        "content": (
            "RAG reduces LLM hallucinations by fetching relevant passages from an external "
            "knowledge base at query time and injecting them into the prompt context. "
            "The model answers using cited evidence rather than relying solely on pretraining memory."
        ),
    },
    {
        "doc_id": "doc-13",
        "title": "Docker Containers and Multi-Stage Builds",
        "category": "DevOps",
        "content": (
            "Containerization packages application binaries and runtime dependencies into portable "
            "images. Multi-stage Dockerfiles compile code in a builder stage and copy only runtime "
            "artifacts into a minimal final image to reduce size and attack surface."
        ),
    },
    {
        "doc_id": "doc-14",
        "title": "Kubernetes Readiness and Liveness Probes",
        "category": "DevOps",
        "content": (
            "Kubernetes uses liveness probes to restart deadlocked containers and readiness probes "
            "to keep uninitialized pods out of load-balancer rotation until dependencies like "
            "databases or ML models finish loading."
        ),
    },
    {
        "doc_id": "doc-15",
        "title": "Event-Driven Microservices with Kafka",
        "category": "Architecture",
        "content": (
            "Apache Kafka decouples producers and consumers using durable, partitioned commit logs. "
            "Consumers read events asynchronously at their own pace, enabling resilient data "
            "pipelines, audit trails, and eventual consistency across services."
        ),
    },
    {
        "doc_id": "doc-16",
        "title": "Circuit Breaker Pattern for Resilience",
        "category": "Architecture",
        "content": (
            "When an upstream service repeatedly times out, a circuit breaker trips open and fails "
            "fast instead of exhausting thread pools. After a cooldown period, it enters half-open "
            "state to probe whether the dependency has recovered."
        ),
    },
    {
        "doc_id": "doc-17",
        "title": "Structured Logging and OpenTelemetry Tracing",
        "category": "Observability",
        "content": (
            "Distributed systems emit JSON logs enriched with trace and span IDs so engineers "
            "can follow a single request across gateway, backend, and database boundaries to "
            "diagnose bottlenecks and failures."
        ),
    },
    {
        "doc_id": "doc-18",
        "title": "CI/CD Pipelines and Automated Regression Testing",
        "category": "DevOps",
        "content": (
            "Continuous Integration runs unit tests, integration suites, linters, and security "
            "scans on every pull request so defects are caught before code is merged or deployed "
            "to production environments."
        ),
    },
]
