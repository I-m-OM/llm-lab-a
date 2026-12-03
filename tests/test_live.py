"""Spends real credit. Skipped unless pytest is given the live option (see conftest.py)."""

import pytest

from llm_lab_a.llm import LiveClient, get_client


@pytest.mark.live
def test_real_api_replies() -> None:
    client = get_client()
    assert isinstance(client, LiveClient), "LAB_API_KEY is missing from ./.env"

    assert client.complete("Reply with the word ok.", max_tokens=16)
