#!/usr/bin/env python3
"""
Simple test runner for the 3 core test categories:
1. Performance (Latency)
2. Memory Usage
3. Functional Tests
"""

import sys
import os
import subprocess
from pathlib import Path


def run_test_file(test_file: str, description: str):
    """Run a single test file and show results."""
    print(f"\n{'='*60}")
    print(f"🧪 {description}")
    print(f"{'='*60}")

    # Set PYTHONPATH to project root
    env = os.environ.copy()
    project_root = Path(__file__).parent.parent  # Go up from tests/ to project root
    env["PYTHONPATH"] = str(project_root)

    try:
        # Run the test file directly as Python script
        result = subprocess.run(
            [sys.executable, f"tests/{test_file}"],  # Add tests/ prefix
            env=env,
            cwd=project_root,
            capture_output=False,  # Show output in real-time
        )

        if result.returncode == 0:
            print(f"\n✅ {description} - COMPLETED")
        else:
            print(f"\n❌ {description} - FAILED (exit code: {result.returncode})")

        return result.returncode == 0

    except Exception as e:
        print(f"\n❌ {description} - ERROR: {e}")
        return False


def main():
    """Run all core tests."""
    print("🚀 Traffic Scene Understanding - Core Testing")
    print("Running 3 essential test categories")

    # Test definitions
    tests = [
        (
            "test_functional_simple.py",
            "Functional Tests (Input Validation & Basic Features)",
        ),
        ("test_performance_simple.py", "Performance Tests (End-to-End Latency)"),
        (
            "test_memory_simple.py",
            "Memory Usage Tests (Memory Consumption Measurement)",
        ),
    ]

    results = {}

    # Run each test
    for test_file, description in tests:
        success = run_test_file(test_file, description)
        results[description] = success

    # Summary
    print(f"\n{'='*60}")
    print(f"📊 TEST SUMMARY")
    print(f"{'='*60}")

    for description, success in results.items():
        status = "✅ PASSED" if success else "❌ FAILED"
        print(f"{status} - {description}")

    total_tests = len(results)
    passed_tests = sum(results.values())

    print(f"\nOverall: {passed_tests}/{total_tests} test categories passed")

    if passed_tests == total_tests:
        print("🎉 All tests completed successfully!")
        return 0
    else:
        print("⚠️  Some tests failed or had issues")
        return 1


if __name__ == "__main__":
    sys.exit(main())
