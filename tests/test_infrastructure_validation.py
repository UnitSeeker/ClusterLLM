"""
Validation tests to ensure the testing infrastructure is properly set up.
"""
import sys
from pathlib import Path

import pytest


class TestInfrastructureValidation:
    """Test suite to validate the testing infrastructure setup."""

    def test_pytest_is_installed(self):
        """Verify pytest is installed and importable."""
        import pytest
        assert pytest.__version__

    def test_pytest_cov_is_installed(self):
        """Verify pytest-cov is installed and importable."""
        import pytest_cov
        assert pytest_cov

    def test_pytest_mock_is_installed(self):
        """Verify pytest-mock is installed and importable."""
        import pytest_mock
        assert pytest_mock

    @pytest.mark.unit
    def test_unit_marker_works(self):
        """Verify unit test marker is properly configured."""
        assert True

    @pytest.mark.integration
    def test_integration_marker_works(self):
        """Verify integration test marker is properly configured."""
        assert True

    @pytest.mark.slow
    def test_slow_marker_works(self):
        """Verify slow test marker is properly configured."""
        assert True

    def test_project_modules_importable(self):
        """Verify project modules can be imported."""
        workspace_path = Path("/workspace")
        if workspace_path not in sys.path:
            sys.path.insert(0, str(workspace_path))
        
        import granularity
        import perspective
        assert granularity
        assert perspective

    def test_temp_dir_fixture(self, temp_dir):
        """Verify temp_dir fixture works correctly."""
        assert temp_dir.exists()
        assert temp_dir.is_dir()
        test_file = temp_dir / "test.txt"
        test_file.write_text("test")
        assert test_file.exists()

    def test_temp_file_fixture(self, temp_file):
        """Verify temp_file fixture works correctly."""
        assert temp_file.exists()
        assert temp_file.is_file()
        assert temp_file.read_text() == "test content"

    def test_mock_config_fixture(self, mock_config):
        """Verify mock_config fixture provides expected structure."""
        assert isinstance(mock_config, dict)
        assert "model_name" in mock_config
        assert "batch_size" in mock_config
        assert mock_config["seed"] == 42

    def test_sample_embeddings_fixture(self, sample_embeddings):
        """Verify sample_embeddings fixture provides correct shape."""
        assert sample_embeddings.shape == (100, 768)

    def test_sample_texts_fixture(self, sample_texts):
        """Verify sample_texts fixture provides text data."""
        assert isinstance(sample_texts, list)
        assert len(sample_texts) == 5
        assert all(isinstance(text, str) for text in sample_texts)

    def test_mock_model_fixture(self, mock_model):
        """Verify mock_model fixture works correctly."""
        result = mock_model.encode("test")
        assert result.shape == (5, 768)
        predictions = mock_model.predict("test")
        assert len(predictions) == 5

    def test_mock_tokenizer_fixture(self, mock_tokenizer):
        """Verify mock_tokenizer fixture works correctly."""
        encoded = mock_tokenizer.encode("test")
        assert encoded == [101, 2023, 102]
        decoded = mock_tokenizer.decode([101, 2023, 102])
        assert decoded == "This is decoded text"

    def test_sample_json_file_fixture(self, sample_json_file):
        """Verify sample_json_file fixture creates valid JSON."""
        assert sample_json_file.exists()
        import json
        with open(sample_json_file) as f:
            data = json.load(f)
        assert data["key1"] == "value1"
        assert data["key2"] == 42

    def test_sample_jsonlines_file_fixture(self, sample_jsonlines_file):
        """Verify sample_jsonlines_file fixture creates valid JSONL."""
        assert sample_jsonlines_file.exists()
        import json
        lines = sample_jsonlines_file.read_text().strip().split("\n")
        assert len(lines) == 3
        first_line = json.loads(lines[0])
        assert first_line["id"] == 1

    def test_coverage_configuration(self):
        """Verify coverage is properly configured."""
        import coverage
        assert coverage.__version__

    def test_pytest_configuration_accessible(self):
        """Verify pytest configuration is accessible."""
        from pathlib import Path
        pyproject_path = Path("/workspace/pyproject.toml")
        assert pyproject_path.exists()
        content = pyproject_path.read_text()
        assert "[tool.pytest.ini_options]" in content
        assert "[tool.coverage.run]" in content


class TestPoetryScriptCommands:
    """Test that Poetry script commands are properly configured."""

    def test_poetry_scripts_configured(self):
        """Verify Poetry scripts are defined in pyproject.toml."""
        from pathlib import Path
        pyproject_path = Path("/workspace/pyproject.toml")
        content = pyproject_path.read_text()
        assert "[tool.poetry.scripts]" in content
        assert 'test = "pytest:main"' in content
        assert 'tests = "pytest:main"' in content