#!/usr/bin/env python3
"""Run the archived controller against a separately provisioned, matching local inference server."""
import argparse
import importlib.util
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=('qwen4', 'davidau'))
    parser.add_argument('--base-url', default='http://127.0.0.1:18080')
    parser.add_argument('--output', type=Path, required=True, help='new directory for this episode')
    args = parser.parse_args()
    controller = 'agent' if args.arm == 'qwen4' else 'david_agent'
    source = Path(__file__).resolve().parent / 'serving' / args.arm / 'runtime' / (controller + '.py')
    spec = importlib.util.spec_from_file_location(controller, source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = module.run(base_url=args.base_url.rstrip('/'), context_tokens=262144, seconds=3900, output_dir=args.output)
    print(f"Episode status: {receipt['status']}")
    return 0 if receipt['status'] in ('submitted', 'time_budget') else 1


if __name__ == '__main__':
    sys.exit(main())
