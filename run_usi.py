#!/usr/bin/env python3
"""USI entry point for GUI tools like ShogiHome or Shogidokoro."""

from shogi_ai.usi import USIProtocol


def main() -> None:
    USIProtocol(name="ShogiAI-Py", author="Scratch").run()


if __name__ == "__main__":
    main()
