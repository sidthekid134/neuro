"""
Real E2E Test Configuration — NO MOCKING

Unlike tests/conftest.py, this conftest does NOT mock MLX, ChromaDB,
or any other system module. Tests in this directory run against the
real model on real hardware with a real database.

Requirements:
- MLX-compatible hardware (Apple Silicon)
- Model available (NEURO_MODEL_PATH in .env)
- ~5-10 minutes per full test run

Run:
    pytest tests_e2e/ -v -s --log-cli-level=DEBUG
"""
