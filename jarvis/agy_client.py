"""Client wrapper for invoking Antigravity CLI (`agy -p`)."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any


VOICE_SYSTEM_PREFIX = (
    "[System context: You are Jarvis, a concise and helpful voice assistant. "
    "Answer clearly in a natural spoken style suitable for text-to-speech, matching the "
    "user's language (English or Chinese). Keep spoken explanations brief and direct; "
    "if code is requested, include it cleanly after a short explanation.]\n\n"
)


class AgyError(RuntimeError):
    """Raised when calling `agy` fails."""


@dataclass
class AgyResponse:
    """Structured result from an `agy -p` invocation."""

    text: str
    conversation_id: str | None = None
    duration_seconds: float | None = None
    raw: dict[str, Any] | None = None


def parse_agy_json_output(stdout: str) -> AgyResponse:
    """Parse JSON output produced by `agy -p --output-format json`."""
    stripped = stdout.strip()
    if not stripped:
        return AgyResponse(text="")

    # Try full stdout first, then fall back to scanning lines from bottom to top
    candidates = [stripped] + [line.strip() for line in reversed(stripped.splitlines()) if line.strip()]
    for candidate in candidates:
        if not candidate.startswith("{"):
            continue
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and ("response" in data or "conversation_id" in data or "status" in data):
            status = str(data.get("status", "SUCCESS")).upper()
            if status not in ("SUCCESS", "OK", ""):
                err_msg = data.get("error") or data.get("message") or data.get("response") or status
                raise AgyError(f"agy returned status {status}: {err_msg}")
            return AgyResponse(
                text=str(data.get("response", "")).strip(),
                conversation_id=data.get("conversation_id"),
                duration_seconds=data.get("duration_seconds"),
                raw=data,
            )

    # Fallback: treat stdout as plain text response
    return AgyResponse(text=stripped)


class AgyClient:
    """Manages non-interactive calls to `agy` with optional conversation continuity."""

    def __init__(
        self,
        agy_bin: str = "agy",
        model: str | None = None,
        effort: str | None = None,
        workdir: str | None = None,
        timeout: int = 120,
        keep_context: bool = True,
        auto_approve: bool = False,
        voice_style_prompt: bool = True,
    ) -> None:
        self.agy_bin = agy_bin
        self.model = model
        self.effort = effort
        self.workdir = workdir
        self.timeout = timeout
        self.keep_context = keep_context
        self.auto_approve = auto_approve
        self.voice_style_prompt = voice_style_prompt
        self.conversation_id: str | None = None

    def reset(self) -> None:
        """Start a fresh agy conversation on the next question."""
        self.conversation_id = None

    def _build_command(self, prompt: str, conversation_id: str | None) -> list[str]:
        binary = shutil.which(self.agy_bin) or self.agy_bin
        cmd = [
            binary,
            "-p",
            prompt,
            "--output-format",
            "json",
            "--disable-slash-commands",
        ]
        if conversation_id:
            cmd.extend(["--conversation", conversation_id])
        if self.model:
            cmd.extend(["--model", self.model])
        if self.effort:
            cmd.extend(["--effort", self.effort])
        if self.auto_approve:
            cmd.append("--dangerously-skip-permissions")
        return cmd

    def _run_once(self, prompt: str, conversation_id: str | None) -> AgyResponse:
        cmd = self._build_command(prompt, conversation_id)
        try:
            proc = subprocess.run(
                cmd,
                cwd=self.workdir,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
        except FileNotFoundError as exc:
            raise AgyError(
                f"Could not find `{self.agy_bin}` in PATH. Install Antigravity CLI or pass `--agy-bin`."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise AgyError(f"`agy` timed out after {self.timeout}s.") from exc

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
            raise AgyError(f"`agy` failed: {detail}")

        return parse_agy_json_output(proc.stdout)

    def ask(self, question: str) -> AgyResponse:
        """Send a user question to `agy` and return the parsed response."""
        clean_q = question.strip()
        if not clean_q:
            return AgyResponse(text="")

        active_conv = self.conversation_id if self.keep_context else None
        prompt = (
            f"{VOICE_SYSTEM_PREFIX}User: {clean_q}"
            if (self.voice_style_prompt and active_conv is None)
            else clean_q
        )

        try:
            resp = self._run_once(prompt, active_conv)
        except AgyError:
            # If resuming an older conversation failed, retry once with a fresh session
            if active_conv is not None:
                self.conversation_id = None
                retry_prompt = f"{VOICE_SYSTEM_PREFIX}User: {clean_q}" if self.voice_style_prompt else clean_q
                resp = self._run_once(retry_prompt, None)
            else:
                raise

        if self.keep_context and resp.conversation_id:
            self.conversation_id = resp.conversation_id

        return resp
