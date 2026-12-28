"""System diagnostics: Python, PyTorch, CUDA/GPU, screen capture, input events.

Run with: python -m app.utils.system_check

Every check is isolated: a missing optional package is reported as a
failure of that check only and never aborts the whole report.
"""

from __future__ import annotations

import platform
import sys
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class CheckResult:
    """Outcome of a single diagnostic check."""

    name: str
    ok: bool
    details: str


def check_python() -> CheckResult:
    """Verify the interpreter is Python 3.11 or newer."""
    version = platform.python_version()
    ok = sys.version_info >= (3, 11)
    detail = f"{version} ({platform.platform()})"
    if not ok:
        detail += " — требуется Python 3.11+"
    return CheckResult("Python", ok, detail)


def check_torch() -> CheckResult:
    """Report the installed PyTorch version and whether it imports."""
    try:
        import torch
    except ImportError as exc:
        return CheckResult("PyTorch", False, f"не установлен: {exc}")
    return CheckResult("PyTorch", True, f"version {torch.__version__}")


def check_cuda() -> CheckResult:
    """Report CUDA availability, GPU name and total VRAM."""
    try:
        import torch
    except ImportError:
        return CheckResult("CUDA/GPU", False, "PyTorch не установлен")
    if not torch.cuda.is_available():
        return CheckResult("CUDA/GPU", False, "CUDA недоступна, будет использован CPU")
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    detail = (
        f"{props.name}, VRAM {vram_gb:.1f} GB, "
        f"CUDA {torch.version.cuda}, compute capability {props.major}.{props.minor}"
    )
    return CheckResult("CUDA/GPU", True, detail)


def check_screen_capture() -> CheckResult:
    """Check that mss can grab at least one monitor."""
    try:
        import mss
    except ImportError as exc:
        return CheckResult("Screen capture (mss)", False, f"не установлен: {exc}")
    try:
        with mss.MSS() as sct:
            monitors = sct.monitors
            count = len(monitors) - 1  # index 0 is the virtual "all monitors" entry
            if count < 1:
                return CheckResult("Screen capture (mss)", False, "мониторы не найдены")
            shot = sct.grab(monitors[1])
            return CheckResult(
                "Screen capture (mss)",
                True,
                f"мониторов: {count}, монитор 1: {shot.width}x{shot.height}",
            )
    except Exception as exc:  # mss raises platform-specific errors
        return CheckResult("Screen capture (mss)", False, f"ошибка захвата: {exc}")


def check_input_events() -> CheckResult:
    """Check that pynput can be imported (no events are sent or recorded)."""
    try:
        import pynput  # noqa: F401
        from pynput import keyboard, mouse  # noqa: F401
    except ImportError as exc:
        return CheckResult("Input events (pynput)", False, f"не установлен: {exc}")
    except Exception as exc:  # backend may fail on some systems
        return CheckResult("Input events (pynput)", False, f"ошибка инициализации: {exc}")
    return CheckResult("Input events (pynput)", True, "модули мыши и клавиатуры доступны")


CHECKS: list[Callable[[], CheckResult]] = [
    check_python,
    check_torch,
    check_cuda,
    check_screen_capture,
    check_input_events,
]


def run_all_checks() -> list[CheckResult]:
    """Run every diagnostic check and return the results."""
    results: list[CheckResult] = []
    for check in CHECKS:
        try:
            results.append(check())
        except Exception as exc:  # never let one check break the report
            results.append(CheckResult(check.__name__, False, f"неожиданная ошибка: {exc}"))
    return results


def format_report(results: list[CheckResult]) -> str:
    """Format check results as a readable text table."""
    lines = []
    for r in results:
        mark = "OK  " if r.ok else "FAIL"
        lines.append(f"[{mark}] {r.name}: {r.details}")
    return "\n".join(lines)


def main() -> int:
    """Print the diagnostic report. Returns 0 if all checks passed, else 1."""
    results = run_all_checks()
    print(format_report(results))
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
