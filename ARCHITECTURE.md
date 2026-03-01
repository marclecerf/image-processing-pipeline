# Architecture Document

## 1. Storage Format

### Image data — NumPy `.npy` files

Each acquired frame is stored as a standalone `.npy` file on the local filesystem.

**Physical path**: `{storage_root}/{job_id}/{iteration:06d}/{label}.npy`

**Why `.npy`?**
- Zero dependencies (numpy is already required)
- Native numpy round-trip: `np.save` / `np.load` preserve dtype and shape exactly
- Supports memory-mapped reads (`np.load(..., mmap_mode='r')`) — zero-copy access
  for large arrays in the Analysis API, important at scale
- Atomic writes: frame is written to a hidden `.tmp` file, then `os.replace()` (rename(2))
  moves it to the final path. Readers never observe partial data.
- Simple to inspect, archive, or stream to cold storage

**Trade-offs vs. alternatives**:
- **HDF5** — better for datasets with many arrays in one file, reduces directory
  entry count, but requires `h5py`, adds complexity for concurrent multi-writer
  access, and makes deletion harder (whole-file vs. per-frame granularity).
- **Zarr / TileDB** — excellent for multidimensional chunked data, but overkill
  for the write-once, read-once-per-frame access pattern here.
- **Raw binaries** — slightly smaller files (no `.npy` header), but lose dtype/shape
  metadata; adds fragility when arrays change shape.

### Metadata — SQLite with WAL mode

All frame metadata (timestamps, settings, job parameters, storage status) lives in
a single SQLite database.

```
metadata.db
├── jobs    (job_id, started_at, completed_at, yaml_source)
└── images  (record_id, job_id, camera_id, label, iteration, timestamp_ns,
             exposure_ms, gain, rate_fps, roi, pixel_format, width, height,
             storage_path, backend_name, is_deleted, deleted_at)
```

**Key schema decisions**:

| Decision | Rationale |
|---|---|
| WAL journal mode | Readers (Analysis API) don't block writers; concurrent reads during active acquisition |
| `UNIQUE(job_id, iteration, label)` | Enforces write-once at the DB level; duplicate inserts raise `IntegrityError` |
| `storage_path` is logical (not physical) | Storage root can move without touching DB rows |
| `timestamp_ns INTEGER` | Integer nanoseconds avoid float precision loss |
| Partial index on `is_deleted = 0` | Lifecycle query `find_expired` touches only live rows; stays fast after millions of deletions |
| Foreign key `images → jobs` | Referential integrity; jobs must be registered before images are inserted |

**Why SQLite and not PostgreSQL/Redis?**
- No infrastructure to run — works out of the box, no network, no auth
- Single-file database — trivially backed up, moved, archived alongside image data
- WAL mode provides the read/write concurrency we need for this workload
- At scale (thousands of cameras), replace with PostgreSQL; the `MetadataDB` abstraction
  means only `pipeline/storage/metadata.py` changes

---

## 2. Concurrency Model

```
┌─────────────────────────────────────────────────────────────────────┐
│  Main thread                                                         │
│  AcquisitionManager.run_all()                                        │
└──────────────────┬──────────────────────────────────────────────────┘
                   │ submits N jobs to ThreadPoolExecutor
         ┌─────────┴──────────────┐
         │                        │
   [job-worker-0]           [job-worker-1]    ...
    waits for cameras         waits for cameras
    claims all-or-nothing     claims all-or-nothing
         │                        │
   [FakeCam0] [FakeCam1]     [FakeCam2]
   acq-thread acq-thread     acq-thread
         │         │              │
         └────┬────┘              │
              │                   │
              ▼                   ▼
         ┌──────────────────────────────┐
         │       queue.Queue            │  (maxsize=500)
         │    WriteTask objects         │
         └──────────────┬───────────────┘
                        │
              ┌─────────┴─────────┐
         [writer-0]  [writer-1]  [writer-2]  [writer-3]
              │           │           │           │
              └───────────┴───────────┴───────────┘
                          │
               ┌──────────┴──────────┐
         LocalStorageBackend      MetadataDB
          (.npy atomic writes)   (per-thread SQLite)

         [lifecycle-runner]   ← daemon thread, runs every 5 min
```

### Key thread-safety decisions

**Camera acquisition threads** (`FakeCamera._acquisition_loop`)
- One thread per camera, delivers frames via callback
- Callback must be fast and non-blocking
- Only enqueues a `WriteTask` into the shared queue — O(1), never touches disk

**WriteQueue + WriterThreadPool**
- `queue.Queue` is thread-safe
- `put_nowait()` drops frames with a warning if full (backpressure policy: drop over block)
- Each writer thread has its own SQLite connection (`threading.local`) — safe under WAL

**Camera claiming** (`AcquisitionManager._claim_cameras`)
- Uses `threading.Condition` + all-or-nothing claim
- A job only starts when ALL its cameras are free simultaneously
- Prevents partial claims and the deadlock they'd cause (A holds cam0 waiting for cam1,
  B holds cam1 waiting for cam0)

**MetadataDB thread safety**
- Each thread gets its own connection via `threading.local`
- WAL mode allows one writer at a time per connection + unlimited concurrent readers
- `UNIQUE` constraint prevents duplicate inserts even if two threads race

**Analysis API**
- Safe to call from multiple threads concurrently (LRU cache uses `RLock`)
- Reads from storage backend don't conflict with ongoing writes (write-once guarantee)
- Can be called during active acquisition — reads query what's already in the DB

### Thread count at 10 cameras × 10 fps

| Thread | Count |
|---|---|
| Camera acquisition threads | 10 |
| Job worker threads | N_jobs |
| Writer threads | 4 (default) |
| Lifecycle runner | 1 |
| Main thread | 1 |
| **Total** | **~17** |

Well within Python's threading limits. GIL is not a bottleneck here: the hot path
(numpy array generation + disk I/O) releases the GIL during I/O operations.

---

## 3. Data Lifecycle

### Retention policy

```python
policy = LifecyclePolicy(retention_days=7, primary_backend=local_backend)
result = policy.run_once(db)
# → {deleted: N, offloaded: 0, errors: 0}
```

- Scans `images WHERE is_deleted = 0 AND timestamp_ns < cutoff`
- Deletes `.npy` file from storage backend
- Sets `is_deleted = 1`, `deleted_at = now()` in metadata DB
- Metadata row is **never deleted** — preserves `summary()` accuracy and enables
  the Analysis API to return a descriptive `ImageDeletedError`

### Cold storage offload

```python
policy = LifecyclePolicy(
    retention_days=30,
    primary_backend=local_backend,
    cold_backend=s3_backend,  # S3StorageBackend stub
)
```

When a `cold_backend` is provided:
1. Read from primary
2. Write to cold
3. Update `backend_name` in DB to point at cold
4. Delete from primary
5. `is_deleted` stays `0` — image is still accessible via cold backend

The Analysis API's `IterationAccessor._fetch()` uses `rec.backend_name` to select
which backend to retrieve from, so this is transparent to callers.

### Pluggable StorageBackend

```python
class StorageBackend(ABC):
    def store(self, logical_path: str, data: np.ndarray) -> None: ...
    def retrieve(self, logical_path: str) -> np.ndarray: ...
    def delete(self, logical_path: str) -> None: ...
    def exists(self, logical_path: str) -> bool: ...
    def backend_name(self) -> str: ...
```

`S3StorageBackend` in `pipeline/storage/s3.py` is a documented stub. To implement it:
- Install `boto3` (`pip install ".[s3]"`)
- Replace the `raise NotImplementedError` bodies with boto3 calls (see module docstring)
- The interface contract (atomic writes, logical paths) is unchanged

---

## 4. Analysis API Design

```python
job = Analysis("job0", storage_root="./data")
img = job[0]["absorption"]  # → np.ndarray
```

### Data flow

1. `job[0]` returns `IterationAccessor(job_id="job0", iteration=0, ...)`
2. `accessor["absorption"]` calls `_fetch("absorption")`
3. Check `LRUDiskCache` — return immediately on hit
4. Query `MetadataDB` for the record
5. If `rec.is_deleted` → raise `ImageDeletedError` with deletion timestamp
6. Select backend by `rec.backend_name` (local / s3 / etc.)
7. Call `backend.retrieve(rec.storage_path)` → `np.ndarray`
8. Store in cache, return

### LRU Disk Cache

- `OrderedDict[key, _CacheEntry]` — O(1) LRU via `move_to_end()` / `popitem(last=False)`
- Bounded by bytes (not item count) — accurate for variable-size arrays
- Backed by disk files in `{cache_root}/{sha1[:2]}/{sha1}.npy` — survives restarts
- Two-level directory layout avoids large flat directories (degrades on most filesystems above ~10k files)
- `RLock` for thread safety

---

## 5. Performance Analysis

### Measured throughput (local demo, macOS, SSD)

| Metric | Result |
|---|---|
| Cameras | 10 |
| Frame rate | 10 fps each |
| Total throughput | **101.4 frames/sec** |
| Data rate | **59.4 MB/sec** (640×480 Mono16) |
| Dropped frames | **0** |

The write queue decouples camera timing from disk I/O — each camera callback returns
in microseconds (just a `queue.put_nowait`), regardless of disk latency.

### Bottleneck analysis

At higher frame rates or larger images, the bottleneck shifts to:

1. **Disk I/O** — `.npy` writes + SQLite inserts; add more writer threads, use NVMe
2. **Queue full → drops** — increase `maxsize` or add writers; monitor `write_queue.stats`
3. **NumPy frame generation** — only relevant for the fake camera; real cameras deliver
   pre-formed buffers via DMA

### Recommendations for higher throughput

- **Memory-mapped writes**: use `np.memmap` for zero-copy frame buffering
- **Batch SQLite inserts**: group metadata inserts into transactions (reduces fsync overhead)
- **Larger writer pool**: 8-16 workers on high-core systems with fast NVMe
- **HDF5 chunked storage**: for very high frame rates, accumulating frames into per-job
  HDF5 files reduces the directory entry count and may improve sequential read performance

---

## 6. Scaling Roadmap

### Current architecture (single node)

```
[FakeCameras] → [WriteQueue] → [WriterThreadPool] → [Local NVMe] + [SQLite]
                                                           ↓
                                                   [Analysis API + LRU Cache]
                                                           ↓
                                                   [Lifecycle Policy] → [S3]
```

This is intentionally a "stepping stone" design:
- **StorageBackend ABC** — swap local for S3/GCS without changing any other code
- **Logical storage paths** — location-independent; metadata doesn't embed physical paths
- **SQLite → PostgreSQL** — `MetadataDB` wraps all DB access; replace the backend only
- **Write queue** — the decoupled queue is the core primitive for distributed scale

### Scaled architecture (thousands of cameras, distributed)

```
┌─────────────────────────────────────────────────────────────────────────┐
│  Acquisition Nodes (many, co-located with cameras)                       │
│                                                                           │
│  GigE Camera → FakeCamera → WriteQueue → Local SSD buffer                │
│                                               ↓                           │
│                                         Kafka / Pulsar topic              │
└────────────────────────────────────────────────────────────────────────-─┘
                                               ↓
┌──────────────────────────────────────────────────────────────────────────┐
│  Ingestion Cluster                                                         │
│                                                                            │
│  Consumer group → S3/GCS writer pool → Object store                       │
│                 → TimescaleDB / PostgreSQL metadata writer                 │
└────────────────────────────────────────────────────────────────────────-─┘
                                               ↓
┌──────────────────────────────────────────────────────────────────────────┐
│  Analysis / Query Layer                                                    │
│                                                                            │
│  Analysis API (unchanged interface) → PostgreSQL metadata                  │
│                                     → S3 image retrieval + Redis cache     │
└────────────────────────────────────────────────────────────────────────-─┘
```

### Required changes vs. current implementation

| Component | Current | At scale |
|---|---|---|
| Camera API | `FakeCamera` in-process | Real GigE/GenICam driver; same `CameraBase` ABC |
| Frame delivery | In-process `queue.Queue` | Kafka/Pulsar topic per camera cluster |
| Image storage | Local `.npy` files | S3/GCS (implement `S3StorageBackend`) |
| Metadata DB | SQLite (single file) | PostgreSQL or TimescaleDB |
| Cache | Process-local `LRUDiskCache` | Redis or Memcached |
| Job scheduler | In-process `ThreadPoolExecutor` | Distributed task queue (Celery/Ray) |
| Lifecycle | Single daemon thread | Scheduled Lambda / k8s CronJob |

### Why current choices are a reasonable stepping stone

1. **`StorageBackend` ABC** — the interface is already defined and `S3StorageBackend`
   is a documented stub. Implementing it requires `~50 lines of boto3` and no
   interface changes anywhere else.

2. **Logical storage paths** — `"job0/000050/absorption.npy"` works identically as a
   local path suffix or an S3 object key. No migration needed.

3. **`MetadataDB` abstraction** — all DB access goes through this class. Swapping
   SQLite for PostgreSQL is a 1-file change (`metadata.py`); all callers are unaffected.

4. **Write queue semantics** — the `WriteTask` dataclass and the decoupled queue pattern
   translate directly to a Kafka message schema. Producers (cameras) are already decoupled
   from consumers (writers); adding a network hop between them is an architectural
   continuation, not a rewrite.

5. **`Analysis` API is location-transparent** — `backend_name` in the metadata row
   selects the retrieval backend. Adding `"s3"` as a valid backend requires only
   implementing `S3StorageBackend` and passing it as `extra_backends` to `Analysis()`.
