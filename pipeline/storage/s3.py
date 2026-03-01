"""S3StorageBackend — stub implementation for cold/archival storage.

This class implements the full ``StorageBackend`` interface so the type
system, lifecycle policy, and Analysis API can reference it without
boto3 being installed.  Actual S3 operations raise ``NotImplementedError``
with a clear message pointing to the implementation guide.

To implement this backend:
1. ``pip install "image-storage-pipeline[s3]"`` (adds boto3)
2. Replace each ``raise NotImplementedError`` body with boto3 calls:
   - ``store``:     ``s3.put_object(Bucket=..., Key=key, Body=buf.getvalue())``
   - ``retrieve``:  ``s3.get_object(...)["Body"].read()`` then ``np.load(BytesIO(...))``
   - ``delete``:    ``s3.delete_object(Bucket=..., Key=key)``
   - ``exists``:    ``s3.head_object(...)`` with a try/except on ClientError 404

Design notes
------------
- Logical path → S3 key: ``"{prefix}/{logical_path}"``
- Arrays are serialised with ``np.save`` into a ``BytesIO`` buffer before upload,
  preserving dtype/shape metadata exactly as the local backend does.
- Multipart upload (``create_multipart_upload`` / ``upload_part`` / ``complete``)
  should be used for large arrays (>5 MB) to achieve atomicity on S3.
"""
from __future__ import annotations

import numpy as np

from pipeline.storage.backend import StorageBackend


class S3StorageBackend(StorageBackend):
    """S3 cold-storage backend (stub — not yet implemented).

    Args:
        bucket:  S3 bucket name.
        prefix:  Key prefix, e.g. ``"pipeline/images"``.
        region:  AWS region, e.g. ``"us-east-1"``.
    """

    def __init__(self, bucket: str, prefix: str = "pipeline", region: str = "us-east-1") -> None:
        self._bucket = bucket
        self._prefix = prefix.rstrip("/")
        self._region = region
        # boto3 client would be initialised here:
        # import boto3
        # self._s3 = boto3.client("s3", region_name=region)

    # ------------------------------------------------------------------
    # StorageBackend interface — to be implemented
    # ------------------------------------------------------------------

    def store(self, logical_path: str, data: np.ndarray) -> None:
        raise NotImplementedError(
            "S3StorageBackend.store() is not yet implemented. "
            "See the docstring in pipeline/storage/s3.py for implementation guidance."
        )

    def retrieve(self, logical_path: str) -> np.ndarray:
        raise NotImplementedError(
            "S3StorageBackend.retrieve() is not yet implemented. "
            "See the docstring in pipeline/storage/s3.py for implementation guidance."
        )

    def delete(self, logical_path: str) -> None:
        raise NotImplementedError(
            "S3StorageBackend.delete() is not yet implemented. "
            "See the docstring in pipeline/storage/s3.py for implementation guidance."
        )

    def exists(self, logical_path: str) -> bool:
        raise NotImplementedError(
            "S3StorageBackend.exists() is not yet implemented. "
            "See the docstring in pipeline/storage/s3.py for implementation guidance."
        )

    def backend_name(self) -> str:
        return "s3"

    # ------------------------------------------------------------------
    # Internal helpers (for reference when implementing)
    # ------------------------------------------------------------------

    def _key(self, logical_path: str) -> str:
        return f"{self._prefix}/{logical_path}"
