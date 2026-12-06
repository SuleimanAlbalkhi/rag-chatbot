"""Streamlit's browser usage statistics must stay off, locally and in the Docker image."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_local_streamlit_config_disables_usage_stats():
    config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert config["browser"]["gatherUsageStats"] is False


def test_docker_image_disables_usage_stats():
    assert "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false" in (ROOT / "Dockerfile").read_text(encoding="utf-8")
