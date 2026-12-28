"""API keys: ``Authorization: Bearer <key>``."""

from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.security.utils import get_authorization_scheme_param

from agentic_rag.core.errors import AuthenticationFailed
from agentic_rag.core.settings import Settings

__all__ = ["is_authorized", "require_api_key"]

_bearer = HTTPBearer(auto_error=False, description="Static API key")


def is_authorized(settings: Settings, authorization: str | None) -> bool:
    if settings.allow_unauthenticated:
        return True
    scheme, token = get_authorization_scheme_param(authorization)
    if scheme.lower() != "bearer" or not token:
        return False
    # Compare with every key, so the time taken does not reveal which one matched.
    matches = [secrets.compare_digest(token.encode(), key.get_secret_value().encode()) for key in settings.api_keys]
    return any(matches)


def require_api_key(request: Request, _: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)]) -> None:
    """A second check behind ``ApiKeyMiddleware``; it also adds the scheme to the OpenAPI document."""
    if not is_authorized(request.app.state.settings, request.headers.get("authorization")):
        raise AuthenticationFailed()
 