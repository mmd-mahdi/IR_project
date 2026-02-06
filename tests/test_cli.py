# tests/test_cli.py

import subprocess
import sys
from pathlib import Path


def test_cli_basic_execution():
    """تست ساده اجرا شدن CLI بدون کرش"""
    cmd = [
        sys.executable,
        "main.py",
        "--query", "test query",
        "--topk", "3"
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=10
        )
        assert result.returncode == 0, f"CLI کرش کرد:\n{result.stderr}"
        assert "سامانه جستجوی متنی" in result.stdout or "IR Project" in result.stdout
    except subprocess.TimeoutExpired:
        assert False, "CLI بیش از ۱۰ ثانیه طول کشید"


def test_cli_with_stemming_flag():
    """چک کردن اینکه فلگ --stem بدون خطا خوانده می‌شود"""
    cmd = [
        sys.executable,
        "main.py",
        "-q", "machine learn",
        "--stem",
        "-k", "4"
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=8)
    assert result.returncode == 0
    assert "stemming فعال: بله" in result.stdout