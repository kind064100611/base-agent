"""Build, search or evaluate the local help RAG snapshot."""
import argparse
from datetime import date
import json
from pathlib import Path

from .knowledge import DEFAULT_INDEX_PATH, HELP_SOURCE, ROOT, RAGSetupError, SupportKnowledge, build_index, evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="本地客服 RAG 检索与评测")
    parser.add_argument("--config", type=Path, help="覆盖默认 rag_tool/config.json 的设置")
    parser.add_argument("--root", type=Path, default=ROOT,
                        help=f"包含 help.md 和 publication.csv 的目录（默认 {Path(HELP_SOURCE).parent}）")
    parser.add_argument("--index-path", type=Path, default=DEFAULT_INDEX_PATH, help="覆盖 SQLite 索引路径")
    parser.add_argument("--date", type=date.fromisoformat, default=date.today())
    parser.add_argument("query", nargs="?", help="build 离线构建；不传查询时运行标注集评测")
    args = parser.parse_args()
    try:
        if args.query == "build":
            print(f"帮助索引已构建：{build_index(args.config, args.root, index_path=args.index_path)}")
            return
        kb = SupportKnowledge.open_prebuilt(args.config, args.root, index_path=args.index_path)
        try:
            result = kb.search("help", args.query, args.date) if args.query else evaluate(kb)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        finally:
            kb.close()
    except (RAGSetupError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
