"""Reasoning by precedent: a case-centric SAR knowledge graph built from SEC filings, used by
LLM agents to forecast revenue acceleration under point-in-time constraints."""

__version__ = "0.1.0"

def main() -> int:
    from .cli import main as _main
    return _main()
