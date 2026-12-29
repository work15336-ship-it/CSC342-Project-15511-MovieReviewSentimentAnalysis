"""Usage:
  python -m scripts.train --mode smoke --model all
  python -m scripts.train --mode full --model all
Smoke artifacts go to models/smoke + results/smoke and never overwrite finals.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from src.trainer import run  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    parser.add_argument("--model", choices=["all", "simple_rnn", "lstm"], default="all")
    args = parser.parse_args()
    kinds = ("simple_rnn", "lstm") if args.model == "all" else (args.model,)
    run(mode=args.mode, kinds=kinds)
