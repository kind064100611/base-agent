"""Interactive synthetic sales demo, with an inference-free structured query path."""
import argparse
import csv
import os
from pathlib import Path
import shlex
import sqlite3
import sys

from agent import Agent, Intent, Reply
from data import DemoData
from gateway import Gateway
from profiles import Profile
from query_scope import is_month

HELP = """/sales 对象 YYYY-MM [地区=华东] [指标=净销量] [对比=同比|环比|YYYY-MM] [分析=原因]
/sales 不调用模型；对象可用 SKU、商品、品类或个人别名。含空格请加引号。
/define 术语或指标    /catalog 商品品类    /knowledge 知识资产
/alias 别名 SKU或品类    /unalias 别名    /aliases 查看词典
/retry 重试自然语言问题    /reset 清空会话（保留词典）    /quit 退出"""


def parse_sales(text: str) -> Intent:
    tokens = shlex.split(text)
    if len(tokens) < 2 or not tokens[0] or not is_month(tokens[1]):
        raise ValueError("用法：/sales 对象 YYYY-MM [地区=华东] [指标=净销量] [对比=同比] [分析=原因]")
    subject, period, *options = tokens
    fields = {}
    options_map = {"地区": "region", "指标": "metric", "对比": "comparison", "分析": "kind"}
    for option in options:
        name, _, value = option.partition("=")
        field = options_map.get(name)
        if not field or not value or field in fields:
            raise ValueError(f"未知、空白或重复的查询条件：{option}。未执行查询。")
        fields[field] = value
    kind = fields.pop("kind", "实绩")
    if kind not in ("实绩", "原因"):
        raise ValueError("分析只能选择实绩或原因。未执行查询。")
    comparison = fields.pop("comparison", "不比较")
    # These are fixed command arguments, not accepted phrasings of natural-language questions.
    comparison = {"同比": "yoy", "环比": "mom", "不比较": "none"}.get(comparison, comparison)
    if comparison not in ("yoy", "mom", "none") and not is_month(comparison):
        raise ValueError("对比应为同比、环比、指定月份或不比较。未执行查询。")
    region = fields.get("region")
    metric = fields.get("metric")
    return Intent("why" if kind == "原因" else "actuals", product=subject, period=period,
                  region="all" if region == "全部" else region, comparison=comparison,
                  metrics=(metric,) if metric else None)


def catalog(data: DemoData) -> str:
    lines = [f"{len(data.products)} 个 SKU｜{len(data.categories)} 个品类｜{len(data.periods)} 个自然月文件"]
    if data.periods:
        lines.append(f"月份文件：{min(data.periods)} 至 {max(data.periods)}。有文件不代表每款商品覆盖完整。")
    assigned = set()
    for name, members in data.categories.items():
        lines.append(f"{name}：" + "、".join(f"{data.products[sku].name}（{sku}）" for sku in members))
        assigned.update(members)
    for sku, product in data.products.items():
        if sku not in assigned:
            lines.append(f"{product.name}（{sku}）")
    return "\n".join(lines)


def knowledge(data: DemoData) -> str:
    lines = ["【业务术语】", *(f"{term}：{text}" for term, text in data.business_terms.items()), "【指标】"]
    lines.extend(f"{metric.name}：{metric.definition}" for metric in data.metrics.values())
    lines.append("【表使用指南】")
    for asset, (grain, keys, coverage, limits) in data.tables.items():
        lines.append(f"{asset}｜粒度：{grain}｜键：{keys}｜覆盖：{coverage}｜{limits}")
    lines.append("【分析框架】")
    lines.extend(f"{name}：{steps}。{limits}" for name, steps, limits in data.frameworks.values())
    return "\n".join(lines)


def command(agent: Agent, text: str) -> Reply | None:
    name, *rest = text.split(maxsplit=1)
    args = rest[0] if rest else ""
    if name == "/sales":
        return agent.submit(parse_sales(args))
    if name == "/define":
        return agent.submit(Intent("definition", term=args or None))
    if name == "/alias":
        parts = shlex.split(args)
        if len(parts) != 2:
            raise ValueError("用法：/alias 个人别名 SKU或品类；含空格请加引号。")
        target = agent.set_alias(*parts)
        return Reply("complete", f"个人别名「{parts[0]}」→ {target}。")
    if name == "/unalias":
        parts = shlex.split(args)
        if len(parts) != 1:
            raise ValueError("用法：/unalias 个人别名；含空格请加引号。")
        removed = agent.remove_alias(parts[0])
        return Reply("complete" if removed else "needs_input", "已删除个人别名。" if removed else "没有这个个人别名。")
    if name == "/aliases":
        return Reply("complete", "\n".join(f"{label} → {target}" for label, target in sorted(agent.aliases.items())) or "暂无个人别名。")
    if name == "/catalog":
        return Reply("complete", catalog(agent.data))
    if name == "/knowledge":
        return Reply("complete", knowledge(agent.data))
    if name == "/reset":
        agent.reset()
        return Reply("complete", "已清空本次会话，保留个人词典。")
    if name == "/help":
        return Reply("complete", HELP)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="本地门店销售问数 Demo（合成数据）")
    parser.add_argument("--model", default=os.environ.get("BASE_AGENT_MODEL"), help="本机代理返回的模型 ID；不设置可离线使用命令")
    parser.add_argument("--offline", action="store_true", help="禁用模型，忽略 BASE_AGENT_MODEL")
    parser.add_argument("--profile", help="选择本地档案，保存个人别名、已解析条件和待重试问题")
    args = parser.parse_args()
    try:
        data = DemoData()
    except (OSError, ValueError, csv.Error, sqlite3.Error) as exc:
        parser.exit(1, f"无法加载演示数据：{exc}\n")
    try:
        model = Gateway(args.model, catalog=data.intent_catalog()) if args.model and not args.offline else None
        agent = Agent(model, data)
        print(f"合成营业数据｜{'自然语言 + 离线命令' if model else '离线命令'}｜/help 查看用法")
        if args.profile:
            try:
                profile = Profile(Path(__file__).resolve().with_name(".demo-state"), args.profile, agent)
                notes = profile.load()
            except (OSError, ValueError) as exc:
                parser.exit(1, f"无法载入本地档案：{exc}。可不加 --profile 启动。\n")

            def save() -> None:
                try:
                    profile.save()
                except OSError as exc:
                    print(f"本地档案未保存，变更仅在本次会话有效：{exc}", file=sys.stderr)

            agent.on_change = save
            print("已启用本地档案。只记录显式添加的别名、当前条件和未完成的问题。")
            for note in notes:
                print(note)
        while True:
            try:
                question = input("\n你：").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if question == "/quit":
                return
            if not question:
                continue
            try:
                if question == "/retry" or not question.startswith("/"):
                    print("正在处理，可按 Ctrl+C 中断。", flush=True)
                    reply = agent.retry() if question == "/retry" else agent.ask(question)
                else:
                    reply = command(agent, question) or Reply("needs_input", "未知命令。使用 /help 查看用法。")
            except KeyboardInterrupt:
                print("\n已中断。可用 /retry 重试未完成的自然语言问题，或用 /reset 清空。")
                continue
            except ValueError as exc:
                reply = Reply("needs_input", str(exc))
            print(f"[{reply.status}]\n{reply.text}")
    finally:
        data.db.close()


if __name__ == "__main__":
    main()
