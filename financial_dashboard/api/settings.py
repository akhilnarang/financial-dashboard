"""JSON endpoints for the dashboard settings."""

from collections.abc import Callable, Coroutine
from typing import Any

from fastapi import APIRouter, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from financial_dashboard.core.routing import SecretBodyRoute
from financial_dashboard.exceptions import UnprocessableEntityException
from financial_dashboard.schemas.settings import (
    SettingRead,
    SettingsPatch,
    SettingsPatchResponse,
)
from financial_dashboard.services.settings import (
    SETTINGS_REGISTRY,
    apply_settings,
    get_all_settings,
    parse_patch_updates,
)


class _NoStoreSecretBodyRoute(SecretBodyRoute):
    """A secret-body route whose 422 also tells clients not to store it."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        """Wrap the handler so a validation error answers with ``no-store``.

        Returns:
            The wrapped handler.
        """
        handler = super().get_route_handler()

        async def no_store(request: Request) -> Response:
            """Run the route. Answer a validation error with ``no-store``.

            Args:
                request: The incoming request.

            Returns:
                The response of the route, or the 422 without the sent values.
            """
            try:
                return await handler(request)
            except RequestValidationError as exc:
                return JSONResponse(
                    status_code=422,
                    content={"detail": jsonable_encoder(exc.errors())},
                    headers={"Cache-Control": "no-store"},
                )

        return no_store


# A settings PATCH can hold an API key or a bot token.
router = APIRouter(route_class=_NoStoreSecretBodyRoute)


@router.get("/settings")
async def settings_list(response: Response) -> list[SettingRead]:
    """List the settings that the settings page shows. Secrets have no value.

    Args:
        response: The outgoing response. The route sets its cache headers.

    Returns:
        The settings in registry order.
    """
    response.headers["Cache-Control"] = "no-store"
    return _setting_rows()


@router.patch("/settings")
async def settings_update(
    payload: SettingsPatch, response: Response
) -> SettingsPatchResponse:
    """Change only the settings that the request sends.

    Unlike the web form, a boolean that is not sent keeps its value. Nothing
    is saved when one value is invalid. A change to a Telegram setting
    restarts the background services. The Telegram base URL, the Telegram
    chat ID and the OpenAI base URL change only on the settings page.

    Args:
        payload: The new value for each setting key.
        response: The outgoing response. The route sets its cache headers.

    Returns:
        The keys whose value changed, and the settings after the change.

    Raises:
        UnprocessableEntityException: A key is unknown or web-only, or a value
            is invalid.
    """
    response.headers["Cache-Control"] = "no-store"
    updates, errors = parse_patch_updates(payload.values)
    if errors:
        raise UnprocessableEntityException(
            detail="; ".join(errors), headers={"Cache-Control": "no-store"}
        )
    changed = await apply_settings(updates)
    return SettingsPatchResponse(changed=sorted(changed), settings=_setting_rows())


def _setting_rows() -> list[SettingRead]:
    """Build the settings that a client may read.

    Returns:
        Every setting except the internal ones. A secret has no value.
    """
    current = get_all_settings()
    rows = []
    for key, defn in SETTINGS_REGISTRY.items():
        if defn.internal:
            continue
        value = current.get(key, defn.default)
        rows.append(
            SettingRead(
                key=key,
                category=defn.category,
                label=defn.label,
                description=defn.description,
                type=defn.data_type,
                value=None if defn.secret else value,
                is_set=bool(value),
                choices=list(defn.choices),
            )
        )
    return rows
