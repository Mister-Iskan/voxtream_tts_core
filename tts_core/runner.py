import argparse
import os
import sys
from contextlib import closing
from pathlib import Path
from threading import Thread

from . import const
from .synthesis.voxtream_bootstrap import prepare_assets


def run_bridge(voices_dir: Path = const.DEFAULT_VOICES_DIR) -> int:
    try:
        from .bridge import Bridge, CommandQueue
        from .runtime import SpeechRuntime, VoXtreamAPI
    except ModuleNotFoundError as error:
        if error.name != "pydantic":
            raise
        print("Pydantic is required to process JSONL commands.", file=sys.stderr)
        return 1

    output_fd = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    queue = CommandQueue()
    with os.fdopen(output_fd, "w", encoding="utf-8", newline="\n", buffering=1) as output:
        bridge = Bridge(queue, output)
        with closing(VoXtreamAPI(bridge.emit, voices_dir=voices_dir)) as api:
            source = os.fdopen(os.dup(sys.stdin.fileno()), "rb")
            with open(os.devnull, "rb") as empty:
                os.dup2(empty.fileno(), sys.stdin.fileno())
            Thread(target=bridge.read, args=(source,), name="tts-stdin", daemon=True).start()
            SpeechRuntime(queue, api).main()
    return bridge.exit_code


def main() -> int:
    parser = argparse.ArgumentParser(description="Local VoXtream3 synthesis over stdin and stdout.")
    parser.add_argument("--prepare", action="store_true", help="Download model resources and verify synthesis.")
    parser.add_argument(
        "--language", action="append", choices=sorted(const.LANGUAGES), metavar="CODE",
        help="Language to verify with --prepare. Repeat for multiple languages. Defaults to all supported languages.",
    )
    parser.add_argument("--voices-dir", type=Path, default=const.DEFAULT_VOICES_DIR,
                        help="Directory for custom MP3 voices (default: ~/.tts-core/voices).")
    args = parser.parse_args()
    if not (3, 12) <= sys.version_info[:2] < (3, 14):
        print("VoXtream3 requires Python 3.12 or 3.13.", file=sys.stderr)
        return 2
    if args.language and not args.prepare:
        parser.error("--language requires --prepare")
    if args.prepare:
        languages = prepare_assets(voices_dir=args.voices_dir, languages=args.language)
        print(f"VoXtream3 is ready. Verified languages: {', '.join(languages)}.")
        return 0
    return run_bridge(args.voices_dir)
