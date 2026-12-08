"""Fetch orchestration service stored on app.state."""

import asyncio
import logging

from financial_dashboard.integrations.email import orchestrator as fetch_orchestrator
from financial_dashboard.db import async_session
from financial_dashboard.services.categorization.merchant_rules import (
    load_merchant_rules,
)
from financial_dashboard.services.categorization.sweep import (
    run_llm_sweep,
    run_review_notify,
    run_rule_sweep,
)
from financial_dashboard.services.categorization.vocabulary import refresh_vocab_cache
from financial_dashboard.services.receivable_matches import run_receivable_match_sweep
from financial_dashboard.services.reminders import check_and_send_reminders
from financial_dashboard.services.screenshot_transactions import (
    run_screenshot_flag_sweep,
)
from financial_dashboard.services.settings import get_setting_int
from financial_dashboard.services.assistant.delivery import recover_assistant_work

logger = logging.getLogger(__name__)


class FetchService:
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self.status = make_poll_status()
        self._poll_loop_task: asyncio.Task | None = None
        self._active_poll_task: asyncio.Task | None = None

    def get_poll_status(self) -> dict:
        """Read the status of the email poll.

        Returns:
            The poll state, its start and finish times, and the stats or the error
            of the last poll.
        """
        return fetch_orchestrator.get_poll_status(self.status)

    async def poll_all(self) -> dict:
        """Run one poll of all enabled fetch rules now.

        The service lock lets only one poll run at a time.

        Returns:
            The stats of the poll.
        """
        return await fetch_orchestrator.poll_all(
            poll_lock=self._lock,
            poll_status=self.status,
        )

    async def trigger_poll(self) -> bool:
        """Start a poll in the background, unless one is in progress.

        Returns:
            True when a poll is started. False when a poll is already in progress.
        """
        status = self.get_poll_status()
        if status["state"] == "polling" or (
            self._active_poll_task and not self._active_poll_task.done()
        ):
            return False
        self._active_poll_task = asyncio.create_task(self.poll_all())
        self._active_poll_task.add_done_callback(self._track_poll_task)
        return True

    async def start_poll_loop(self) -> None:
        """Start the background loop that polls at each interval.

        A second call does nothing while the loop is alive.
        """
        if self._poll_loop_task and not self._poll_loop_task.done():
            return
        self._poll_loop_task = asyncio.create_task(self._poll_loop())

    async def stop_poll_loop(self) -> None:
        """Cancel the background poll loop and wait until it ends."""
        if self._poll_loop_task is not None:
            self._poll_loop_task.cancel()
            try:
                await self._poll_loop_task
            except asyncio.CancelledError:
                pass
            self._poll_loop_task = None

    def _track_poll_task(self, task: asyncio.Task) -> None:
        try:
            task.result()
        except Exception:
            logger.exception("Manual poll failed")
        finally:
            if self._active_poll_task is task:
                self._active_poll_task = None

    async def _poll_loop(self) -> None:
        while True:
            try:
                await self.poll_all()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Background poll failed")

            try:
                if sent := await check_and_send_reminders():
                    logger.info("Sent %d payment reminder(s)", sent)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Reminder check failed")

            try:
                await run_categorization_cycle()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Categorization sweep failed")

            interval = max(1, get_setting_int("poll_interval_minutes", 15)) * 60
            await asyncio.sleep(interval)


async def run_categorization_cycle() -> None:
    """Run the periodic work that follows an email poll.

    Recover stale assistant work, categorize new transactions with the rules
    and the model, send the review prompts, run the match and flag sweeps, and
    resume interrupted assistant turns and deliveries. A failure of a side task
    is logged and does not stop the rest.
    """
    # Reuse the existing fetch-cycle lifecycle for assistant lease recovery;
    # this avoids introducing a second process-wide polling loop.
    try:
        async with async_session() as session:
            await recover_assistant_work(session)
            await session.commit()
    except Exception:
        # Categorization remains useful during first-boot/test lifecycles where
        # the assistant tables have not been created yet.
        logger.exception("Assistant interaction recovery failed")
    # Refresh merchant-rule cache first so CLI edits land without a restart.
    await load_merchant_rules()
    await run_rule_sweep()
    await run_llm_sweep()
    await run_review_notify()
    try:
        await run_receivable_match_sweep()
    except Exception:
        logger.exception("Receivable match sweep failed")
    try:
        await run_screenshot_flag_sweep()
    except Exception:
        logger.exception("Screenshot flag sweep failed")
    # Category creation can happen through web/API/manual paths in another
    # worker. Refresh only after those services have committed their writes so
    # a rolled-back transaction never leaks a vocabulary version into cache.
    async with async_session() as session:
        await refresh_vocab_cache(session)
    try:
        from financial_dashboard.services.assistant.orchestrator import (
            resume_claimed_interactions,
        )
        from financial_dashboard.services import telegram
        from financial_dashboard.services.settings import (
            is_telegram_assistant_enabled,
        )

        if not is_telegram_assistant_enabled():
            return
        await resume_claimed_interactions(
            bot=telegram.tg_app.bot if telegram.tg_app is not None else None
        )
    except Exception:
        logger.exception("Assistant turn recovery failed")
    try:
        await telegram.dispatch_pending_deliveries()
    except Exception:
        logger.exception("Assistant delivery recovery failed")


def make_poll_status() -> dict:
    """Build the status record of a service that has not polled yet.

    Returns:
        A status dict in the idle state, with no times, stats, error or
        progress.
    """
    return {
        "state": "idle",
        "started_at": None,
        "finished_at": None,
        "last_stats": None,
        "last_error": None,
        "progress": None,
    }
