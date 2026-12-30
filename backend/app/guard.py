"""Single-workspace access control and body limits before JSON decoding."""

from secrets import compare_digest

from starlette.datastructures import Headers
from starlette.concurrency import run_in_threadpool
from app.ops.workspace import authorize
from starlette.responses import JSONResponse

from app.config import settings

MAX_BYTES = 2 * 1024 * 1024


class RequestGuard:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] == "/health":
            return await self.app(scope, receive, send)

        # Public provider endpoints do their own source-specific authentication
        # against the raw, size-bounded body. No other routes bypass the guard.
        hook = (
            scope["method"] == "POST"
            and scope["path"].startswith(("/hooks/", "/v1/"))
            and (
                scope["path"].count("/") == 2
                or scope["path"] in ("/hooks/slack/commands", "/hooks/teams/commands")
            )
        )
        login = scope["method"] == "POST" and scope["path"] in (
            "/auth/github/start",
            "/auth/github/finish",
        )
        if (scope["path"].startswith("/ops/") or login) and not settings.API_KEY:
            return await JSONResponse(
                {"detail": "Set RCA_API_KEY to enable Operations."}, 503
            )(scope, receive, send)
        scope.setdefault("state", {})["actor"] = {
            "role": "owner",
            "login": "Workspace owner",
        }
        authorization = Headers(scope=scope).get("authorization", "")
        if settings.API_KEY and authorization.startswith(
            ("Bearer rct_", "Bearer rci_")
        ):
            from app.ops.teams import resolve

            team = await run_in_threadpool(
                resolve, authorization[7:], scope["path"], scope["method"]
            )
            if not team:
                return await JSONResponse({"detail": "Workspace access denied."}, 401)(
                    scope, receive, send
                )
            scope["state"].update(
                team=team, actor={"role": "responder", "login": "Team " + team}
            )
        elif settings.API_KEY and not hook and not login:
            auth = Headers(scope=scope).get("authorization", "")
            if not compare_digest(auth.encode(), f"Bearer {settings.API_KEY}".encode()):
                member = await run_in_threadpool(
                    authorize,
                    auth.removeprefix("Bearer ") if auth.startswith("Bearer ") else "",
                    scope["path"],
                    scope["method"],
                )
                if not member:
                    return await JSONResponse(
                        {"detail": "Sign in or check workspace permissions."},
                        401,
                        headers={"WWW-Authenticate": "Bearer"},
                    )(scope, receive, send)
                scope["state"]["actor"] = member

        if scope["method"] != "POST":
            return await self.app(scope, receive, send)

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body.extend(message["body"])
            if len(body) > MAX_BYTES:
                return await JSONResponse({"detail": "Request exceeds 2 MiB"}, 413)(
                    scope, receive, send
                )
            if not message.get("more_body"):
                break

        async def replay():
            nonlocal body
            if body is None:
                return await receive()
            payload, body = bytes(body), None
            return {"type": "http.request", "body": payload, "more_body": False}

        await self.app(scope, replay, send)
