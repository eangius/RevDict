"""
ABOUT: command line utility to build language packs.
usage: revdict-packs --help  (console script declared in packs/pyproject.toml)
"""

import argparse
import logging
import sys

from revdict_packs import log
from revdict_packs.build import Build, PackConfig

STEPS = (
    "build_lexicon",  # terms, definitions, senses & spellings
    "build_embeddings",  # one full-length vector per definition
    "eval",  # score candidate vector reductions on the language's eval set, if it has one
    "build_pack",  # reduce vectors & write the distributable pack
)


def command_line() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a language pack.",
        prog="revdict-packs",  # the console script name
    )
    parser.add_argument(
        "step",
        help="pipeline step to run (cached outputs are reused); 'build_all' runs every step in order; 'install' "
        "copies the built pack and model into the revdict data folder ($REVDICT_HOME, else the per-user one); "
        "'release' writes the full pack's release archive and updated registry into build/release (uploading is "
        "manual); 'quality' measures the built pack end to end (see revdict_packs.quality)",
        choices=("build_all", *STEPS, "install", "release", "quality"),
    )
    parser.add_argument(
        "lang",
        help="language to build",
        choices=PackConfig.languages(),
        nargs="?",
        default="en",
    )
    parser.add_argument(
        "--sample",
        help="build from N random terms (plus anchors) for a quick run",
        type=int,
        default=None,  # full build
    )
    return parser.parse_args()


def main() -> None:
    args = command_line()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")  # stderr
    build = Build(args.lang, args.sample)
    actions = {
        "build_lexicon": build.lexicon,
        "build_embeddings": build.embeddings,
        "eval": build.evaluate,
        "build_pack": build.assemble,
        "install": build.install,
        "release": build.release,
        "quality": build.quality,
    }
    try:
        for step in STEPS if args.step == "build_all" else (args.step,):
            if step != "eval" or build.config.eval is not None:  # languages without an eval set skip it
                actions[step]()
    except KeyboardInterrupt:
        log.warning("interrupted")
        sys.exit(128 + 2)  # shell convention


if __name__ == "__main__":
    main()
