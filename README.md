# Image Storage Pipeline

A camera image acquisition, storage, and analysis pipeline. Acquires images
from emulated GigE Vision cameras, stores them with full metadata, manages
data lifecycle, and provides a Python API for analysis.

## Quick Start

```bash
# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate   # macOS/Linux
# .venv\Scripts\activate   # Windows

# Install
pip install -e ".[dev]"

# Run the command-line demo (~10 seconds)
python scripts/demo.py

# Run tests
pytest tests/ -v
```

## Demo Sections

```bash
# All sections (acquisition → analysis → lifecycle → throughput)
python scripts/demo.py

# Individual sections
python scripts/demo.py --section acquisition
python scripts/demo.py --section analysis
python scripts/demo.py --section lifecycle
python scripts/demo.py --section throughput

# Keep data after demo (inspect the SQLite DB and .npy files)
python scripts/demo.py --data-dir ./demo_data

# "Interactive" demo with 5-min long job list,
# 1-minute lifecycle policy, and simple
# GUI wrapping the Analysis API.
# (By default, data in ./data/demo_long)
python scripts/demo_long.py

```

## Job Files

Jobs are defined in YAML. Each top-level key is a job name. Under it, each
key is a camera ID with per-camera acquisition settings.

```yaml
# jobs/demo_quick.yaml
job0:
  cam0:
    exposure_ms: 5
    rate_fps: 10
    num_frames: 30
    label: 'absorption'
  cam1:
    exposure_ms: 2
    rate_fps: 10
    num_frames: 30
    label: 'reference'
```

**Iteration model**: each camera captures `num_frames` frames independently
at `rate_fps`. The frame index (0-based) is the *iteration* stored in the
schema as `job_id/iteration/label`. Different cameras in the same job can
have different frame counts and rates.

## Python Analysis API

```python
from pipeline import Analysis
from pipeline.analysis import ImageDeletedError

job = Analysis("job0", storage_root="./data")

# Summary statistics
s = job.summary()
# → {'iterations_completed': 30, 'cameras': ['cam0', 'cam1'],
#    'labels': ['absorption', 'reference'], 'total_images': 60, ...}

# Access images
img = job[0]["absorption"]    # numpy array, shape e.g. (640, 480), dtype uint16
img = job[50]["reference"]

# Graceful error on deleted images
try:
    img = job[0]["absorption"]
except ImageDeletedError as e:
    print(e)  # "Image data ... has been permanently deleted (deleted 42s ago)"
```

## Running the Throughput Benchmark

```bash
python scripts/demo.py --section throughput
```

Runs 10 cameras simultaneously at 10 fps (100 frames/sec total).  Default
image size is 640×480 Mono16 (~600 KB/frame → ~60 MB/sec).

## Project Structure

```
pipeline/
├── camera/          # FakeCamera (GigE Vision / GenICam emulation)
├── storage/
│   ├── backend.py   # StorageBackend ABC
│   ├── local.py     # LocalStorageBackend (.npy files)
│   ├── s3.py        # S3StorageBackend stub
│   ├── metadata.py  # MetadataDB (SQLite, WAL mode)
│   └── writer.py    # WriteQueue + WriterThreadPool
├── acquisition/
│   ├── config.py    # JobConfig + YAML loader
│   ├── job.py       # JobRunner
│   └── manager.py   # AcquisitionManager (concurrent jobs)
├── lifecycle/
│   └── policy.py    # LifecyclePolicy + BackgroundLifecycleRunner
└── analysis.py      # Analysis API + LRUDiskCache

jobs/
├── example.yaml         # Full spec example
├── demo_quick.yaml      # Quick ~10s demo
└── throughput_test.yaml # 10-camera benchmark
```

## Lifecycle Policy

```python
from pipeline.lifecycle import LifecyclePolicy, BackgroundLifecycleRunner
from pipeline.storage import LocalStorageBackend, MetadataDB

backend = LocalStorageBackend("./data/images")
db = MetadataDB("./data/metadata.db")

# Delete images older than 7 days, preserve metadata
policy = LifecyclePolicy(retention_days=7, primary_backend=backend)

# Run in background every 5 minutes
with BackgroundLifecycleRunner(policy, db, interval_seconds=300):
    ...  # acquisition runs here

# Or run once manually
result = policy.run_once(db)
# → {'deleted': 42, 'offloaded': 0, 'errors': 0}
```

## Adding Cold Storage (S3)

The `StorageBackend` ABC in `pipeline/storage/backend.py` defines the interface.
`S3StorageBackend` in `pipeline/storage/s3.py` is a documented stub — see its
module docstring for the boto3 implementation guide.

```python
from pipeline.storage.s3 import S3StorageBackend

cold = S3StorageBackend(bucket="my-bucket", prefix="pipeline")
policy = LifecyclePolicy(retention_days=30, primary_backend=local, cold_backend=cold)
```

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for storage format choices, concurrency
model, and the scaling roadmap.
