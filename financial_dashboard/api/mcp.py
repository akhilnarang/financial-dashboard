"""The MCP endpoint: one stateless JSON-RPC message per POST."""

import json

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import JsonValue

from financial_dashboard.core.deps import AsyncSessionDep
from financial_dashboard.services.mcp import (
    INVALID_REQUEST,
    PARSE_ERROR,
    PROTOCOL_VERSIONS,
    JsonRpcResponse,
    error_response,
    handle_message,
)

router = APIRouter()


def verify_mcp_request(request: Request) -> None:
    """Accept only a non-browser client.

    The auth middleware has already checked the bearer token. A browser always
    sends Origin on a cross-site POST, and MCP clients do not, so any Origin is
    refused. That blocks DNS rebinding and cross-site posts.

    Args:
        request: The incoming request.

    Raises:
        HTTPException: 403 for a browser origin, 400 for an unknown protocol
            version.
    """
    if request.headers.get("origin") is not None:
        raise HTTPException(status_code=403, detail="browser origins are refused")
    version = request.headers.get("mcp-protocol-version")
    if version is not None and version not in PROTOCOL_VERSIONS:
        raise HTTPException(status_code=400, detail="unsupported MCP protocol version")


@router.post("/mcp", dependencies=[Depends(verify_mcp_request)])
async def mcp(request: Request, session: AsyncSessionDep) -> Response:
    """Answer one JSON-RPC message.

    A request gets a JSON reply. A notification or a client response gets 202
    with no body. A body that is not one valid JSON-RPC message gets 400.

    Args:
        request: The incoming request. Its body is the JSON-RPC message.
        session: The database session of the request.

    Returns:
        The HTTP response for the message.
    """
    try:
        message = json.loads(await request.body())
    except ValueError:
        reply = error_response(None, PARSE_ERROR, "the body is not JSON")
        return JSONResponse(_reply_body(reply), 400)
    reply = await handle_message(
        session,
        message,
        fetch_service=getattr(request.app.state, "fetch_service", None),
    )
    if reply is None:
        return Response(status_code=202)
    # A message that is not valid JSON-RPC is refused at the HTTP level too.
    invalid = reply.error is not None and reply.error.code == INVALID_REQUEST
    return JSONResponse(_reply_body(reply), 400 if invalid else 200)


@router.get("/mcp", dependencies=[Depends(verify_mcp_request)])
async def mcp_stream() -> Response:
    """Refuse the event stream. This server answers each POST and sends nothing else.

    Returns:
        A 405 response that allows only POST.
    """
    return Response(status_code=405, headers={"Allow": "POST"})


@router.delete("/mcp", dependencies=[Depends(verify_mcp_request)])
async def mcp_end_session() -> Response:
    """Refuse a session end. The server keeps no session.

    Returns:
        A 405 response that allows only POST.
    """
    return Response(status_code=405, headers={"Allow": "POST"})


def _reply_body(reply: JsonRpcResponse) -> dict[str, JsonValue]:
    """Serialize a reply, keeping the null fields of the rows.

    The output schema requires every row field, null or not. Only the unset
    protocol fields, such as ``error`` on a result, are left out.
    """
    return reply.model_dump(mode="json")
