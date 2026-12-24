"""Route classes for the JSON API."""

from collections.abc import Callable, Coroutine
from typing import Any

from fastapi import Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute


class SecretBodyRoute(APIRoute):
    """A route whose 422 errors leave out the sent values.

    The default 422 echoes each bad value, and for a body-level error the
    whole body. A body that holds a credential must not come back.
    """

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        """Wrap the handler so a validation error drops its ``input`` values.

        Returns:
            The wrapped handler.
        """
        handler = super().get_route_handler()

        async def without_input(request: Request) -> Response:
            """Run the route. Drop the sent values from a validation error.

            Args:
                request: The incoming request.

            Returns:
                The response of the route.

            Raises:
                RequestValidationError: The request is invalid. The errors hold
                    no sent values.
            """
            try:
                return await handler(request)
            except RequestValidationError as exc:
                errors = [
                    {key: value for key, value in error.items() if key != "input"}
                    for error in exc.errors()
                ]
                raise RequestValidationError(errors) from None

        return without_input
