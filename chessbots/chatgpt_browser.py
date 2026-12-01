from __future__ import annotations

from pathlib import Path
import random
import re
import threading
import time
from typing import Any

from playwright.sync_api import BrowserContext, Page, TimeoutError as PlaywrightTimeoutError, sync_playwright


CHATGPT_URL = "https://chatgpt.com"
DEFAULT_CHROME_PATH = "/usr/bin/google-chrome"
UCI_PATTERN = re.compile(r"\b([a-h][1-8][a-h][1-8][qrbn]?)\b", re.IGNORECASE)


class ChatGPTBrowserAgent:
    def __init__(
        self,
        profile_dir: str | Path,
        *,
        chrome_path: str = DEFAULT_CHROME_PATH,
        startup_timeout_seconds: float = 120.0,
        response_timeout_seconds: float = 120.0,
        min_request_interval_seconds: float = 20.0,
        page_settle_seconds: float = 3.0,
    ) -> None:
        self.profile_dir = Path(profile_dir)
        self.chrome_path = chrome_path
        self.startup_timeout_seconds = startup_timeout_seconds
        self.response_timeout_seconds = response_timeout_seconds
        self.min_request_interval_seconds = min_request_interval_seconds
        self.page_settle_seconds = page_settle_seconds
        self._lock = threading.RLock()
        self._playwright = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._last_request_started_at = 0.0
        self._rng = random.Random()

    def close(self) -> None:
        with self._lock:
            if self._page is not None:
                try:
                    self._page.close()
                except Exception:
                    pass
                self._page = None
            if self._context is not None:
                try:
                    self._context.close()
                except Exception:
                    pass
                self._context = None
            if self._playwright is not None:
                try:
                    self._playwright.stop()
                except Exception:
                    pass
                self._playwright = None

    def request_move(
        self,
        *,
        color: str,
        payload: dict[str, Any],
        blind: bool,
    ) -> str:
        with self._lock:
            self._respect_request_spacing()
            page = self._ensure_page()
            self._wait_for_verification_if_needed(page)
            prompt = self._build_prompt(color=color, payload=payload, blind=blind)
            previous_count = self._assistant_message_count(page)
            input_locator = self._find_input(page)
            if input_locator is None:
                raise RuntimeError("ChatGPT input box was not found. Sign in to ChatGPT in the opened Chrome window.")
            self._submit_prompt(page, prompt, input_locator)
            reply = self._wait_for_reply(page, previous_count)
            match = UCI_PATTERN.search(reply)
            if not match:
                raise RuntimeError(f"ChatGPT reply did not contain a UCI move: {reply[:200]}")
            return match.group(1).lower()

    def _ensure_page(self) -> Page:
        if self._page is not None and not self._page.is_closed():
            try:
                self._page.bring_to_front()
            except Exception:
                pass
            return self._page

        self.profile_dir.mkdir(parents=True, exist_ok=True)
        if self._playwright is None:
            self._playwright = sync_playwright().start()
        if self._context is None:
            self._context = self._playwright.chromium.launch_persistent_context(
                str(self.profile_dir),
                executable_path=self.chrome_path,
                headless=False,
            )
        pages = self._context.pages
        self._page = pages[0] if pages else self._context.new_page()
        self._page.goto(CHATGPT_URL, wait_until="domcontentloaded", timeout=int(self.startup_timeout_seconds * 1000))
        time.sleep(self.page_settle_seconds)
        try:
            self._page.bring_to_front()
        except Exception:
            pass
        return self._page

    def _respect_request_spacing(self) -> None:
        now = time.monotonic()
        wait_seconds = self.min_request_interval_seconds - (now - self._last_request_started_at)
        if wait_seconds > 0:
            time.sleep(wait_seconds)
        self._last_request_started_at = time.monotonic()

    def _build_prompt(self, *, color: str, payload: dict[str, Any], blind: bool) -> str:
        moves = payload.get("moves_san") or []
        moves_text = " ".join(moves) if moves else "(none)"
        if blind:
            last_user_move = payload.get("last_move_san") if payload.get("last_move_actor") == "user" else None
            return (
                f"You are playing blindfold chess as {color}. "
                "You are not allowed to see the board position. "
                f"Moves so far: {moves_text}. "
                f"The opponent's latest move was: {last_user_move or 'unknown'}. "
                "Choose a legal chess move. "
                "Reply with exactly one move in UCI format and nothing else."
            )
        return (
            f"You are playing chess as {color}. "
            f"Current FEN: {payload.get('fen')}. "
            f"Moves so far: {moves_text}. "
            "Choose a legal chess move. "
            "Reply with exactly one move in UCI format and nothing else."
        )

    def _assistant_message_count(self, page: Page) -> int:
        selectors = [
            "[data-message-author-role='assistant']",
            "article [data-message-author-role='assistant']",
        ]
        for selector in selectors:
            try:
                count = page.locator(selector).count()
                if count:
                    return count
            except Exception:
                continue
        return 0

    def _find_input(self, page: Page):
        selectors = [
            "#prompt-textarea",
            "textarea",
            "[contenteditable='true'][role='textbox']",
            "[contenteditable='true']",
        ]
        deadline = time.monotonic() + self.startup_timeout_seconds
        while time.monotonic() < deadline:
            self._wait_for_verification_if_needed(page, timeout_seconds=5.0, raise_on_timeout=False)
            for selector in selectors:
                locator = page.locator(selector).first
                try:
                    if locator.is_visible(timeout=1000):
                        return locator
                except Exception:
                    continue
            time.sleep(1.0)
        return None

    def _submit_prompt(self, page: Page, prompt: str, input_locator) -> None:
        self._wait_for_verification_if_needed(page)
        try:
            input_locator.click()
        except Exception:
            pass
        self._clear_and_type_prompt(input_locator, prompt)
        time.sleep(self._rng.uniform(0.6, 1.2))
        if self._click_send_button(page):
            return
        try:
            input_locator.press("Enter")
            return
        except Exception:
            pass
        try:
            page.keyboard.press("Enter")
            return
        except Exception:
            pass
        raise RuntimeError("ChatGPT prompt was filled, but the send action could not be triggered.")

    def _clear_and_type_prompt(self, input_locator, prompt: str) -> None:
        try:
            input_locator.press("Control+A")
        except Exception:
            pass
        try:
            input_locator.press("Backspace")
        except Exception:
            pass
        input_locator.type(prompt, delay=self._rng.randint(35, 90))

    def _click_send_button(self, page: Page) -> bool:
        selectors = [
            "button[data-testid='send-button']",
            "button[aria-label='Send prompt']",
            "button[aria-label='Send message']",
            "button[aria-label^='Send']",
            "form button[type='submit']",
        ]
        for selector in selectors:
            button = page.locator(selector).first
            try:
                if button.is_visible(timeout=500) and button.is_enabled(timeout=500):
                    button.hover(timeout=1000)
                    time.sleep(self._rng.uniform(0.2, 0.7))
                    button.click(timeout=1000)
                    return True
            except Exception:
                continue
        return False

    def _wait_for_reply(self, page: Page, previous_count: int) -> str:
        deadline = time.monotonic() + self.response_timeout_seconds
        last_text = ""
        stable_since = 0.0
        while time.monotonic() < deadline:
            self._wait_for_verification_if_needed(page, timeout_seconds=5.0, raise_on_timeout=False)
            text = self._latest_assistant_text(page, previous_count)
            if text:
                if text == last_text:
                    if stable_since == 0.0:
                        stable_since = time.monotonic()
                    elif time.monotonic() - stable_since >= 2.0:
                        return text
                else:
                    last_text = text
                    stable_since = 0.0
            time.sleep(1.0)
        raise RuntimeError("Timed out waiting for a ChatGPT move.")

    def _latest_assistant_text(self, page: Page, previous_count: int) -> str:
        selectors = [
            "[data-message-author-role='assistant']",
            "article [data-message-author-role='assistant']",
        ]
        for selector in selectors:
            locator = page.locator(selector)
            try:
                count = locator.count()
            except Exception:
                continue
            if count <= previous_count:
                continue
            try:
                text = locator.nth(count - 1).inner_text(timeout=1000).strip()
            except (Exception, PlaywrightTimeoutError):
                continue
            if text:
                return text
        return ""

    def _wait_for_verification_if_needed(
        self,
        page: Page,
        timeout_seconds: float | None = None,
        *,
        raise_on_timeout: bool = True,
    ) -> None:
        if not self._verification_present(page):
            return
        deadline = time.monotonic() + (timeout_seconds if timeout_seconds is not None else self.startup_timeout_seconds)
        while time.monotonic() < deadline:
            if not self._verification_present(page):
                time.sleep(self._rng.uniform(1.0, 2.0))
                return
            time.sleep(1.0)
        if raise_on_timeout:
            raise RuntimeError("ChatGPT is asking for human verification. Complete it in the Chrome window and wait.")

    def _verification_present(self, page: Page) -> bool:
        selectors = [
            "iframe[title*='challenge' i]",
            "iframe[src*='captcha' i]",
            "iframe[src*='challenge' i]",
            "[data-testid*='captcha' i]",
            "text='Verify you are human'",
            "text='I am human'",
            "text='Are you human?'",
            "text='Complete the security check'",
            "text='Checking if the site connection is secure'",
        ]
        for selector in selectors:
            try:
                if page.locator(selector).first.is_visible(timeout=250):
                    return True
            except Exception:
                continue
        return False
