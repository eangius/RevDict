"""
ABOUT: command line for managing revdict's data folder.
usage: revdict --help  (console script declared in library/pyproject.toml)
"""

import argparse
import sys
from pathlib import Path

from revdict import storage
from revdict.engine import DEFAULT_LANG
from revdict.errors import Error
from revdict.installer import download, installed, remove


def command_line(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"Manage {__package__}'s language packs.",
        prog=__package__,  # the console script name
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        help="data folder",
        type=Path,
        default=storage.root(),
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "download",
        help="install or update a language pack and the embedding model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    ).add_argument(
        "lang",
        help="language code",
        nargs="?",
        default=DEFAULT_LANG,
    )
    commands.add_parser(
        "list",
        help="list installed language packs",
    )
    commands.add_parser(
        "remove",
        help="delete an installed language pack",
    ).add_argument(
        "lang",
        help="language code",  # no default: deletion must be explicit
    )
    return parser.parse_args(arguments)


def main(arguments: list[str] | None = None) -> None:
    args = command_line(arguments)
    try:
        if args.command == "download":
            download(args.lang, data_dir=args.data_dir)
        elif args.command == "remove":
            remove(args.lang, data_dir=args.data_dir)
        else:
            print("\n".join(installed(data_dir=args.data_dir)) or f"no packs in {args.data_dir}")
    except Error as error:
        sys.exit(f"{__package__}: {error}")
    except KeyboardInterrupt:
        print(f"{__package__}: interrupted", file=sys.stderr)
        sys.exit(128 + 2)  # shell convention


if __name__ == "__main__":
    main()
