"""Shared fixtures for all tests."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from pipeline.storage.local import LocalStorageBackend
from pipeline.storage.metadata import MetadataDB


@pytest.fixture
def tmp_dir(tmp_path):
    """Temporary directory for each test."""
    return tmp_path


@pytest.fixture
def storage_root(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    return root


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "metadata.db"


@pytest.fixture
def backend(storage_root):
    return LocalStorageBackend(storage_root)


@pytest.fixture
def db(db_path):
    return MetadataDB(db_path)
