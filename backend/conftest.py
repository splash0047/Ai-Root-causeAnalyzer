"""
Pytest configuration — ensures imports resolve from backend/ directory
"""
import sys
import os

# Ensure backend/ is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Never write test runs to a developer's database or contact optional providers.
import tempfile

_test_dir = tempfile.TemporaryDirectory()
os.environ["DATABASE_URL"] = f"sqlite:///{_test_dir.name}/test.db"
os.environ["APP_ENV"] = "test"
for key in ("RCA_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "PINECONE_API_KEY"):
    os.environ[key] = ""
