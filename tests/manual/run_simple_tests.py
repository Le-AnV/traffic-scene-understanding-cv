#!/usr/bin/env python3
"""Manual script runner for functional, performance, and memory benchmarks."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def run_test_file(test_file: str, description: str) -> bool:
    """Run a single manual test script as a subprocess."""
    print(f"\n{'=' * 60}")
    print(description)
    print(f"{'=' * 60}")

    project_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, str(Path("tests/manual") / test_file)],
        cwd=project_root,
        check=False,
    )
    return result.returncode == 0


def main() -> int:
    """Run all manual benchmark scripts."""
    tests = [
        ("test_functional_simple.py", "Functional Tests (Input Validation)"),
        ("test_performance_simple.py", "Performance Tests (End-to-End Latency)"),
        ("test_memory_simple.py", "Memory Usage Tests"),
    ]
    results = {desc: run_test_file(fname, desc) for fname, desc in tests}
    passed = sum(results.values())
    print(f"\nOverall: {passed}/{len(results)} manual test scripts passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
