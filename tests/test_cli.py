# tests/test_cli_simple.py

import subprocess
import sys


def test_cli_minimal_execution():
    """تست اجرای ساده فقط با -q"""
    cmd = [sys.executable, "main.py", "-q", "animal"]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=False,
        timeout=12
    )

    assert result.returncode == 0, \
        f"CLI با شکست مواجه شد\nSTDERR: {result.stderr.decode('utf-8', errors='replace')}"

    stdout = result.stdout.decode('utf-8', errors='replace')
    assert "نتایج برتر" in stdout or "امتیاز" in stdout, \
        "خروجی باید شامل نتایج جستجو باشد"