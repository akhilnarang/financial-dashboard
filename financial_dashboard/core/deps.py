"""FastAPI dependencies for financial-dashboard."""

from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.db import async_session


async def get_session() -> AsyncGenerator[AsyncSession]:
    """Open one database session for one request.

    FastAPI routes use this as a dependency. The session closes when the request ends.

    Yields:
        The open session.
    """
    async with async_session() as session:
        yield session


AsyncSessionDep = Annotated[AsyncSession, Depends(get_session)]
