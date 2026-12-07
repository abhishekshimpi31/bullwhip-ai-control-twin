"""Shared pytest fixtures for Bullwhip AI Control Twin test suite."""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.digital_twin import load_supply_chain_config, load_twin_inputs


@pytest.fixture(scope="session")
def twin_data():
    """Load the 1.06 MB serving parquet feed, SKU risk profile, and supply chain config once."""
    feed_df, risk_df = load_twin_inputs()
    sc_config = load_supply_chain_config()
    return feed_df, risk_df, sc_config
