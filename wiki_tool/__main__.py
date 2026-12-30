"""Prepare draft inputs, verify releases, or print a public Wiki index without network access."""
from argparse import ArgumentParser
from datetime import date
import json
from pathlib import Path
import sys

from . import PolicyWiki
from .compiler import MANIFEST, ROOT, SOURCE_ROOT, compile_release, prepare_draft, read
from .schema import iso_day


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "build", "lint", "index"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--source-id", action="append", default=[], help="prepare 可重复指定政策发布 ID")
    parser.add_argument("--date", default=date.today().isoformat(), help="index 的适用日期 YYYY-MM-DD")
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            print(json.dumps(prepare_draft(args.source_root, args.source_id), ensure_ascii=False, indent=2))
        elif args.command == "build":
            # Approving/promoting the candidate release is a separate review action.
            sys.stdout.buffer.write(compile_release(args.root, args.source_root).manifest)
        elif args.command == "lint":
            if compile_release(args.root, args.source_root).manifest != read(args.root / MANIFEST):
                raise ValueError("Wiki 发布快照与离线构建不匹配，请核对并重新发布。")
            print("Wiki release verified.")
        else:
            wiki = PolicyWiki(args.root, source_root=args.source_root)
            day = iso_day(args.date)
            print(f"# 政策 Wiki 目录（{day}）\n")
            for entry in wiki.list_index(day, customer=None, tenant_id="logistics"):
                print(f"- `{entry['wiki_id']}`｜{entry['category']}｜{entry['title']}：{entry['summary']}")
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
