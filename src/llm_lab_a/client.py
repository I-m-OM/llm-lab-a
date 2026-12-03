"""App-level helper. Uses the mock client unless the run is explicitly live (see llm.py)."""

from llm_lab_a.llm import get_client


def ask(prompt: str) -> str:
    """Send a single user prompt and return the text reply."""
    return get_client().complete(prompt)
