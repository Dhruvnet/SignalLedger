"""
tests/conftest.py

Loads .env into os.environ before any test runs. Without this, pytest never
sees SEC_USER_AGENT / other .env values — python-dotenv doesn't auto-load,
something has to call load_dotenv() explicitly.
"""

from dotenv import load_dotenv # pyright: ignore[reportMissingImports]

load_dotenv()