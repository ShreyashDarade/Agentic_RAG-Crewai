"""What every other package shares: settings, errors, schemas, value types and the worker pool.

CrewAI reads these switches when it is first imported, and every module imports this package before CrewAI.
"""

import os

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("CREWAI_DISABLE_VERSION_CHECK", "true")
 