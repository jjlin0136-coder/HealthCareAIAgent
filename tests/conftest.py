"""
Shared pytest fixtures for the MedReason test suite.

`conftest.py` is auto-loaded by pytest; anything defined here is available
to every test in this directory without explicit import.
"""

import pytest

from ai_agent.patient_profile import clear_profile


@pytest.fixture(autouse=True)
def reset_profile_around_each_test():
    """
    Wipe the persisted patient profile before AND after every test so cases
    are independent. Without this, profile state from one test would leak
    into the next and tests would pass or fail depending on order.
    """
    clear_profile()
    yield
    clear_profile()
