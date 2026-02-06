# tests/test_cli.py

import subprocess
import sys


def test_cli_basic_execution():
    """تست اجرا شدن CLI بدون کرش"""
    cmd = [
        sys.executable,
        "main.py",
        "--query", "test query",
        "--topk", "3"
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=False,  # ← مهم: text=False برای جلوگیری از decode خودکار
        timeout=12
    )

    assert result.returncode == 0, (
        f"CLI کرش کرد (کد {result.returncode})\n"
        f"STDERR: {result.stderr.decode('utf-8', errors='replace') if result.stderr else 'خالی'}"
    )

    # چک وجود خروجی (حداقل 20 بایت)
    stdout_bytes = result.stdout or b''
    assert len(stdout_bytes) > 20, "خروجی CLI خیلی کوتاه یا خالی است"


def test_cli_with_stemming_flag():
    """تست فلگ --stem"""
    cmd = [
        sys.executable,
        "main.py",
        "-q", "machine learn",
        "--stem",
        "-k", "4"
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=False,
        timeout=10
    )

    assert result.returncode == 0, (
        f"CLI با فلگ --stem کرش کرد\n"
        f"STDERR: {result.stderr.decode('utf-8', errors='replace') if result.stderr else 'خالی'}"
    )

    stdout_bytes = result.stdout or b''
    assert len(stdout_bytes) > 20, "خروجی CLI با --stem خالی یا خیلی کوتاه است"