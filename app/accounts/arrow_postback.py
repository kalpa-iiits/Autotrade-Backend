"""Receive Arrow notifications and reconcile against the authenticated order book."""

import hmac

from fastapi import APIRouter, HTTPException, Request

router = APIRouter(include_in_schema=False)


def _signature(request: Request, user_id: int) -> str:
    key = request.app.state.arrow_postback_key
    return hmac.digest(key.encode(), f"arrow-postback:{user_id}".encode(), "sha256").hex()


def postback_path(request: Request, user_id: int) -> str:
    return f"/api/arrow/postback/{user_id}/{_signature(request, user_id)}"


@router.api_route("/arrow/postback/{user_id}/{signature}", methods=["GET", "HEAD", "POST"])
async def arrow_postback(request: Request, user_id: int, signature: str):
    expected = _signature(request, user_id)
    if not hmac.compare_digest(signature.encode(), expected.encode()):
        raise HTTPException(404, "Postback URL not found")
    if request.method == "POST":
        # The notification is only a wake-up. Its body cannot change order or position state.
        request.app.state.accounts.notify_arrow_postback(user_id)
    return {"status": "accepted"}
