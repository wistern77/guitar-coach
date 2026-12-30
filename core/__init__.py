"""Core engine for the guitar practice assistant.

Business logic only: this package must never import CLI/web frameworks
(`typer`, `rich`, `argparse`, `fastapi`) or call `print()`/`input()`. All
data crosses module boundaries through the Pydantic models in
`core.schemas`.
"""
