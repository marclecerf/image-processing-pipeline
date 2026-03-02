# Scaled Architecture Alternatives

This document proposes two alternatives to the Kafka/Pulsar broker architecture described in
`ARCHITECTURE.md §6 — Scaling Roadmap`. Both alternatives assume the same problem scope
(thousands of cameras, distributed acquisition and analysis) and preserve the existing
`StorageBackend`, `CameraBase`, and `Analysis` API contracts wherever possible.

---

## Context: The existing "Scaled Architecture"

The reference architecture in ARCHITECTURE.md routes frames through a message broker
(Kafka or Pulsar) sitting between the acquisition nodes and a dedicated ingestion cluster:

```
Acquisition Nodes  →  Local SSD buffer  →  Kafka / Pulsar topic
                                                    ↓
                              Ingestion Cluster  (consumer group)
                                     ↓                   ↓
                              S3 / GCS writer       TimescaleDB /
                              pool                  PostgreSQL
                                                         ↓
                              Analysis API  →  PostgreSQL + S3 + Redis cache
```

The broker provides durable replay, back-pressure, and fan-out. The alternatives below
trade those properties for either operational simplicity (Alternative A) or raw analytical
throughput and format efficiency (Alternative B).

---

## Alternative A — Serverless Edge-Push

![Serverless Edge-Push diagram](alt-a-serverless-edge-push.svg)

### Overview

Acquisition nodes push frames **directly to S3** (or GCS) using presigned URLs or
IAM-role credentials — eliminating the message broker and always-on ingestion cluster
entirely. An S3 event notification triggers a serverless function (AWS Lambda / Google
Cloud Functions) that writes the frame metadata to a fully managed, auto-scaling
database (DynamoDB or Aurora Serverless). Object lifecycle and tiering are handled
natively by S3 Intelligent-Tiering, replacing the `LifecyclePolicy` class with a
bucket policy declaration.

### Data flow

```
[GigE Camera]
     ↓  DMA buffer
[Acquisition Agent]   ←  CameraBase ABC unchanged
     ↓  NVMe ring buffer (backpressure)
[Direct S3 PUT]       ←  presigned URL or IAM role, multipart, TLS
     ↓
[S3 / GCS Object Store]  ← Standard → Standard-IA → Glacier (Intelligent-Tiering)
     ↓  S3 Event Notification
[SQS / Pub-Sub Queue]
     ↓
[Lambda / Cloud Function]  →  [DynamoDB / Aurora Serverless]
                                     ↓  (same logical schema)
                                [Analysis API]
                                  ↓          ↓
                          [CloudFront CDN]  [DynamoDB metadata query]
                          [global read cache]
```

### What changes vs. the Kafka architecture

| Component | Kafka architecture | Alternative A |
|---|---|---|
| Frame delivery | Kafka/Pulsar topic | Direct S3 PUT (presigned URL) |
| Ingestion cluster | Always-on consumer group | None (Lambda auto-scales) |
| Image storage | S3 (after consumer writes) | S3 (direct from node) |
| Metadata DB | PostgreSQL / TimescaleDB | DynamoDB / Aurora Serverless |
| Lifecycle | LifecyclePolicy class | S3 Intelligent-Tiering bucket policy |
| Read cache | Redis | CloudFront CDN |

### What stays the same

- `StorageBackend` ABC — `S3StorageBackend` stub in `pipeline/storage/s3.py` is used
  as-is; only the writer path changes (camera node calls `backend.store()` directly
  instead of going through the writer pool).
- `CameraBase` ABC — the camera callback now enqueues into a local NVMe ring buffer
  whose drain thread calls `S3StorageBackend.store()`.
- `Analysis` API interface — `job[iter]["label"]` still returns `np.ndarray`; the
  `backend_name` column in DynamoDB selects the `S3StorageBackend` for retrieval.
- `ImageDeletedError` semantics — the metadata row is never deleted; `is_deleted` flag
  and `deleted_at` are preserved in DynamoDB.

### Trade-offs

**Advantages**
- No broker infrastructure to provision, monitor, or scale.
- Scales to zero between jobs — cost is purely per-PUT and per-Lambda invocation.
- S3 Intelligent-Tiering eliminates all custom lifecycle code.
- CloudFront CDN is a global, managed replacement for the process-local `LRUDiskCache`.

**Disadvantages**
- No event replay. Once a Lambda invocation fails and its retry budget is exhausted,
  the metadata write is lost (mitigated by SQS dead-letter queue, but not equivalent
  to Kafka's consumer-group offset replay).
- S3 PUT throughput is limited to ~3,500 writes/s per key prefix. At very high camera
  counts, prefix sharding by `job_id[:2]` is required.
- Lambda cold-start latency (~100 ms) adds jitter to metadata writes. Not a problem for
  analysis (reads are decoupled) but may affect real-time dashboards.

---

## Alternative B — Apache Arrow Flight + Columnar Storage

![Arrow Flight + Columnar diagram](alt-b-arrow-flight-columnar.svg)

### Overview

This architecture replaces the per-frame `.npy` write pattern with an
**Apache Arrow** native pipeline: frames flow as Arrow `RecordBatch` objects
(zero-copy, no serialisation) from the camera agent through
**Arrow Flight** (gRPC/HTTP2) to an ingestion cluster that batches them into
compressed **Parquet** files. An **Apache Iceberg** catalog (backed by PostgreSQL)
manages the Parquet files as a structured table with ACID guarantees, time-travel,
and predicate pushdown — completely replacing the `MetadataDB` abstraction.
The `Analysis` API queries data via **DuckDB** with full SQL semantics over the
Iceberg table.

### Data flow

```
[GigE Camera]
     ↓  DMA buffer
[Arrow Acq Agent]   ←  CameraBase ABC unchanged; allocates Arrow RecordBatch
     ↓  zero-copy, numpy-compatible, no serialisation
[Arrow Flight Server]  (per acquisition node)
     ↓  Arrow Flight (gRPC / HTTP2) — high-throughput binary transport
[Arrow Flight Client]  (ingestion cluster)
     ↓
[Parquet Writer]  ←  batches 1 s of RecordBatches → columnar Parquet file (LZ4)
     ↓                              ↓
[S3 / MinIO]              [Apache Iceberg Catalog]
(Parquet files)           (ACID · time-travel · partition pruning · PostgreSQL catalog)
     ↓                              ↓
[Analysis API]  →  [DuckDB + Iceberg]  ←  SELECT data WHERE job_id=… iteration=…
                →  [Redis Cluster]        distributed cache; replaces LRUDiskCache
```

### What changes vs. the Kafka architecture

| Component | Kafka architecture | Alternative B |
|---|---|---|
| In-process frame format | `np.ndarray` → `WriteTask` | Arrow `RecordBatch` (zero-copy) |
| Network transport | Kafka topic | Arrow Flight (gRPC/HTTP2) |
| Image storage format | Individual `.npy` files | Parquet (columnar, time-windowed) |
| Metadata DB | PostgreSQL / TimescaleDB | Apache Iceberg catalog (PostgreSQL-backed) |
| Analysis query engine | SQL via PostgreSQL | DuckDB over Iceberg/Parquet |
| Read cache | Redis | Redis Cluster (unchanged role) |

### What stays the same

- `CameraBase` ABC — the frame callback places data into an Arrow `RecordBatch`
  (a numpy-compatible view; no copy). The `data` field is still a `numpy.ndarray`.
- `Analysis` API interface — `job[iter]["label"]` unchanged; DuckDB translates this
  into `SELECT data FROM images WHERE job_id=? AND iteration=? AND label=?` with
  Iceberg partition pruning.
- `ImageDeletedError` — Iceberg supports soft deletes via equality-delete files;
  `is_deleted=true` rows are filtered at the catalog layer, not removed.

### Parquet storage layout

```
s3://frames/
  job0/
    absorption/
      date=2026-03-01/
        part-0001.parquet    ← ~1 s of frames, all iterations for this label
        part-0002.parquet
    fluorescence/
      date=2026-03-01/
        part-0001.parquet
```

Each Parquet file contains a batch of iterations for one `(job_id, label)` pair.
Reading all labels for a single iteration requires a column predicate scan:
```sql
SELECT * FROM images
WHERE job_id = 'job0' AND iteration = 42
```
Iceberg pushes the `iteration=42` predicate to the Parquet column stats, skipping
files that don't contain that iteration. This is significantly faster than N
individual `np.load()` calls at scale.

### Trade-offs

**Advantages**
- **Zero-copy write path**: Arrow `RecordBatch` flows from camera DMA buffer to
  the Flight wire without any serialisation. Eliminates the `np.save()` cost per frame.
- **Efficient batch reads**: reading an entire iteration (all labels) is a single
  column scan over one or two Parquet files, not N separate `np.load()` calls.
- **Iceberg replaces MetadataDB entirely**: ACID guarantees, time-travel (point-in-time
  queries), schema evolution, and partition pruning — without writing custom SQL.
- **SQL-queryable at any scale**: `SELECT` directly in DuckDB, Spark, or Trino over
  the same Parquet files with no pipeline changes.

**Disadvantages**
- **Higher write latency**: frames must accumulate for ~1 s before the Parquet file
  is flushed. Not suitable for use-cases requiring sub-second frame availability.
- **Operational complexity**: Apache Iceberg catalog + Arrow Flight deployment is
  substantially more involved than a Kafka consumer group.
- **Iceberg learning curve**: the `MetadataDB` abstraction is replaced by a new
  paradigm; schema changes and migration require Iceberg DDL rather than SQLite
  migrations.

---

## Comparison Summary

| Criterion | Kafka broker (current) | Alt A — Serverless | Alt B — Arrow Flight |
|---|---|---|---|
| Operational complexity | Medium (broker + consumer cluster) | Low (no always-on servers) | High (Flight + Iceberg + Parquet) |
| Write latency | Low (in-memory topic) | Medium (S3 PUT ~10–50 ms) | High (1 s batch window) |
| Replay / reprocessing | ✓ Kafka offset replay | ✗ No replay | ✓ Iceberg time-travel |
| Burst tolerance | ✓ Broker buffers spikes | ✗ S3 PUT rate limits | ✓ Flight back-pressure |
| Read performance | Medium (S3 + Redis) | Medium (S3 + CloudFront) | **High** (columnar + DuckDB) |
| Cost at low utilisation | High (always-on cluster) | **Low** (scale-to-zero) | Medium (ingestion always-on) |
| Code changes required | Moderate | Small (S3StorageBackend + DynamoDB adapter) | Large (RecordBatch, Iceberg catalog, DuckDB backend) |
| Best fit | High-throughput continuous acquisition | Bursty / scheduled jobs, cloud-first | ML-heavy workloads, analytical query patterns |
