"""FastAPI real-time inference service and alerting layer."""

from graphguard.api.app import create_app
from graphguard.api.service import GraphGuardInferenceService

__all__ = ["GraphGuardInferenceService", "create_app"]
