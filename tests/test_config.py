"""Fast checks for the Week 4 operating thresholds (decision D6)."""

import pytest

# The app runtime installs pydantic-settings; skip locally if it is absent.
pytest.importorskip("pydantic_settings")

from app.config import Settings  # noqa: E402
from app.policy import decide  # noqa: E402
from app.schemas import Action  # noqa: E402


def test_production_defaults_match_d6() -> None:
    # Ignore any local .env so the shipped defaults are what is checked.
    settings = Settings(_env_file=None)
    assert settings.toxicity_allow_threshold == 0.25
    assert settings.toxicity_review_threshold == 0.85


def test_d6_policy_boundaries() -> None:
    assert decide(0.2499, 0.25, 0.85) is Action.ALLOW
    assert decide(0.25, 0.25, 0.85) is Action.REVIEW
    assert decide(0.85, 0.25, 0.85) is Action.REVIEW
    assert decide(0.8501, 0.25, 0.85) is Action.BLOCK
