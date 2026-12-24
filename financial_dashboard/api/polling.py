from fastapi import APIRouter, Request, Response

from financial_dashboard.schemas.polling import PollStatusResponse, PollTriggerResponse

router = APIRouter()


@router.get("/poll/status", response_model=PollStatusResponse)
async def poll_status(request: Request) -> PollStatusResponse:
    """Return the state of the background email poll.

    Args:
        request: The incoming request. It gives access to the fetch service.

    Returns:
        The poll status. The state is idle when the fetch service does not run.
    """
    service = getattr(request.app.state, "fetch_service", None)
    if service is None:
        return PollStatusResponse(state="idle")
    return PollStatusResponse.model_validate(service.get_poll_status())


@router.post("/poll")
async def poll_start(request: Request, response: Response) -> PollTriggerResponse:
    """Start an email poll in the background, as the web poll button does.

    Args:
        request: The incoming request. It gives access to the fetch service.
        response: The outgoing response. The route sets its cache headers.

    Returns:
        Whether this request started a poll. GET /api/poll/status follows it.
    """
    response.headers["Cache-Control"] = "no-store"
    service = getattr(request.app.state, "fetch_service", None)
    return PollTriggerResponse(
        started=service is not None and await service.trigger_poll()
    )
