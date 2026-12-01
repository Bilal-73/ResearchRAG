import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

# The suite is fully offline (LLM providers and Qdrant are faked). Placeholder
# keys let the tests run on a fresh clone or in CI without a .env file. A real
# .env, or a variable already set in the environment, still takes precedence.
for _name, _value in {
    "GROQ_API_KEY": "test-key",
    "OPENROUTER_API_KEY": "test-key",
}.items():
    os.environ.setdefault(_name, _value)
