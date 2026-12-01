"""Validate/reuse the completed test pass on Windows, macOS and Linux.

The frozen analyze.py is preserved byte-for-byte because protocol.json hashes it.
This separate compatibility entry point normalizes paths at runtime only. It
requires the saved completed test pass and cannot start a new evaluation.

Usage: python analyze_portable.py test
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util

BASE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['test'])
    parser.parse_args()
    required = ['protocol.json', 'test_evaluation_started.json',
                'test_evaluation_completed.json', 'results/test_predictions.csv']
    if any(not (BASE / path).is_file() for path in required):
        raise SystemExit('A complete archived test pass is required. Restore the original records; this entry point does not create a new test evaluation.')
    spec = importlib.util.spec_from_file_location('frozen_concrete_analysis', BASE / 'analyze.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    original.digest = lambda path: hashlib.sha256(Path(str(path).replace('\\', '/')).read_bytes()).hexdigest()
    original.test_once()


if __name__ == '__main__':
    main()
