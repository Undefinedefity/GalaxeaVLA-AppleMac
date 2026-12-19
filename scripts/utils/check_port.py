"""Return success when a TCP endpoint accepts a connection."""

from __future__ import annotations

import argparse
import socket


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--timeout", type=float, default=0.2)
    args = parser.parse_args()
    try:
        with socket.create_connection((args.host, args.port), timeout=args.timeout):
            return 0
    except OSError:
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
