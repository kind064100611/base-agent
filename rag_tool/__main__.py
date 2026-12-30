"""Search the local corpus or run its retrieval benchmark."""
import argparse
from datetime import date
import json
from pathlib import Path

from .knowledge import COLLECTIONS, SupportKnowledge, evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="本地客服 RAG 检索与评测")
    parser.add_argument("--config", type=Path, help="覆盖默认 rag_tool/config.json 的设置")
    parser.add_argument("--collection", choices=COLLECTIONS, default="help")
    parser.add_argument("--date", type=date.fromisoformat, default=date.today())
    parser.add_argument("query", nargs="?", help="不传查询时运行标注集评测")
    args = parser.parse_args()
    kb = SupportKnowledge(args.config)
    try:
        result = kb.search(args.collection, args.query, args.date) if args.query else evaluate(kb)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        kb.db.close()


if __name__ == "__main__":
    main()
