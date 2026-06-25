"""Ensure the api root is importable as the test root (so `app` and `tests` resolve)."""

import os
import sys
import tempfile
from pathlib import Path

# Keep tests hermetic: never make real LLM calls during the suite.
os.environ["WAV_ANALYZER_LLM_ENABLED"] = "false"
# Never auto-kick the background reprocessor when the app starts up under tests
# (a TestClient lifespan would otherwise scan/refresh the real on-disk corpus).
os.environ.setdefault("WAV_ANALYZER_REPROCESS_ON_STARTUP", "0")
# Keep the durable job registry out of the repo during tests (the module-global
# JobManager rehydrates from it at import). Per-test isolation overrides this.
os.environ.setdefault("WAV_ANALYZER_JOBS", tempfile.mkdtemp(prefix="wav_jobs_test_"))

ROOT = Path(__file__).parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
