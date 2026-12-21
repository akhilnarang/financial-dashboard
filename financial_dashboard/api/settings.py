"""JSON endpoints for the dashboard settings."""

from fastapi import APIRouter, Response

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

# A settings PATCH can hold an API key or a bot token.
router = APIRouter(route_class=SecretBodyRoute)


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
    restarts the background services.

    Args:
        payload: The new value for each setting key.
        response: The outgoing response. The route sets its cache headers.

    Returns:
        The keys whose value changed, and the settings after the change.

    Raises:
        UnprocessableEntityException: A key is unknown or a value is invalid.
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
    """Build the settings that a client may read and change.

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
