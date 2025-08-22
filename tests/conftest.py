"""
Shared pytest fixtures and configuration for all tests.
"""
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, Generator, List
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for test files."""
    temp_path = Path(tempfile.mkdtemp())
    yield temp_path
    if temp_path.exists():
        shutil.rmtree(temp_path)


@pytest.fixture
def temp_file(temp_dir: Path) -> Generator[Path, None, None]:
    """Create a temporary file in the temp directory."""
    temp_file_path = temp_dir / "test_file.txt"
    temp_file_path.write_text("test content")
    yield temp_file_path
    if temp_file_path.exists():
        temp_file_path.unlink()


@pytest.fixture
def mock_config() -> Dict[str, Any]:
    """Provide a mock configuration dictionary."""
    return {
        "model_name": "test-model",
        "batch_size": 32,
        "learning_rate": 0.001,
        "num_epochs": 10,
        "output_dir": "/tmp/test_output",
        "seed": 42,
        "device": "cpu"
    }


@pytest.fixture
def sample_embeddings() -> np.ndarray:
    """Generate sample embeddings for testing."""
    np.random.seed(42)
    return np.random.randn(100, 768)


@pytest.fixture
def sample_texts() -> List[str]:
    """Provide sample text data for testing."""
    return [
        "This is a test sentence.",
        "Another example text for testing.",
        "Machine learning is fascinating.",
        "Natural language processing tasks.",
        "Clustering algorithms are useful."
    ]


@pytest.fixture
def sample_clusters() -> Dict[str, Any]:
    """Provide sample cluster data."""
    return {
        "num_clusters": 3,
        "labels": [0, 0, 1, 1, 2],
        "centroids": np.random.randn(3, 768),
        "inertia": 0.85
    }


@pytest.fixture
def mock_model():
    """Create a mock model for testing."""
    model = MagicMock()
    model.encode = MagicMock(return_value=np.random.randn(5, 768))
    model.predict = MagicMock(return_value=np.array([0, 1, 0, 1, 2]))
    return model


@pytest.fixture
def mock_tokenizer():
    """Create a mock tokenizer for testing."""
    tokenizer = MagicMock()
    tokenizer.encode = MagicMock(return_value=[101, 2023, 102])
    tokenizer.decode = MagicMock(return_value="This is decoded text")
    tokenizer.batch_encode_plus = MagicMock(return_value={
        "input_ids": [[101, 2023, 102]],
        "attention_mask": [[1, 1, 1]]
    })
    return tokenizer


@pytest.fixture
def sample_json_file(temp_dir: Path) -> Path:
    """Create a sample JSON file for testing."""
    json_path = temp_dir / "test_data.json"
    data = {
        "key1": "value1",
        "key2": 42,
        "key3": [1, 2, 3],
        "key4": {"nested": "data"}
    }
    with open(json_path, "w") as f:
        json.dump(data, f)
    return json_path


@pytest.fixture
def sample_jsonlines_file(temp_dir: Path) -> Path:
    """Create a sample JSONL file for testing."""
    jsonl_path = temp_dir / "test_data.jsonl"
    lines = [
        json.dumps({"id": 1, "text": "First line"}),
        json.dumps({"id": 2, "text": "Second line"}),
        json.dumps({"id": 3, "text": "Third line"})
    ]
    jsonl_path.write_text("\n".join(lines))
    return jsonl_path


@pytest.fixture
def mock_openai_client():
    """Create a mock OpenAI client for testing."""
    client = MagicMock()
    response = MagicMock()
    response.choices = [MagicMock(message=MagicMock(content="Generated response"))]
    client.chat.completions.create = MagicMock(return_value=response)
    return client


@pytest.fixture
def sample_triplets() -> List[tuple]:
    """Provide sample triplet data for testing."""
    return [
        ("anchor1", "positive1", "negative1"),
        ("anchor2", "positive2", "negative2"),
        ("anchor3", "positive3", "negative3")
    ]


@pytest.fixture
def sample_pairs() -> List[tuple]:
    """Provide sample pair data for testing."""
    return [
        ("text1", "text2", 0.85),
        ("text3", "text4", 0.32),
        ("text5", "text6", 0.91)
    ]


@pytest.fixture(autouse=True)
def reset_environment():
    """Reset environment variables before each test."""
    original_env = os.environ.copy()
    yield
    os.environ.clear()
    os.environ.update(original_env)


@pytest.fixture
def mock_dataset():
    """Create a mock dataset for testing."""
    dataset = MagicMock()
    dataset.__len__ = MagicMock(return_value=100)
    dataset.__getitem__ = MagicMock(return_value={"text": "sample", "label": 1})
    dataset.map = MagicMock(return_value=dataset)
    dataset.filter = MagicMock(return_value=dataset)
    return dataset


@pytest.fixture
def capture_logs(caplog):
    """Fixture to capture log messages during tests."""
    with caplog.at_level("DEBUG"):
        yield caplog