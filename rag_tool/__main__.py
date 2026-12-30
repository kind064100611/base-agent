"""Build, search or evaluate the local help RAG snapshot."""
import argparse
from datetime import date
import json
from pathlib import Path

from .knowledge import RAGSetupError, SupportKnowledge, build_index, evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="本地客服 RAG 检索与评测")
    parser.add_argument("--config", type=Path, help="覆盖默认 rag_tool/config.json 的设置")
    parser.add_argument("--date", type=date.fromisoformat, default=date.today())
    parser.add_argument("query", nargs="?", help="build 离线构建；不传查询时运行标注集评测")
    args = parser.parse_args()
    try:
        if args.query == "build":
            print(f"帮助索引已构建：{build_index(args.config)}")
            return
        kb = SupportKnowledge.open_prebuilt(args.config)
        try:
            result = kb.search("help", args.query, args.date) if args.query else evaluate(kb)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        finally:
            kb.close()
    except (RAGSetupError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
