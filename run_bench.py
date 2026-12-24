#!/usr/bin/env python3
"""pybench-dl-serve runner.

    python run_bench.py --interpreter <path|name> --suite <all|axis[,axis]> --mode <quick|full> --output <json>

The host interpreter running this script is never the one being measured."""
import sys

from harness.cli import main

sys.exit(main())
