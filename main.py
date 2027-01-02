"""Interactive sales assistant, with an inference-free structured query path."""
import argparse
import csv
from datetime import date
import json
import os
from pathlib import Path
import shlex
import sqlite3
import sys
from uuid import uuid4

from agent import Agent, Intent, IntentError, ModelError, Reply, model_error_reply
from campaign import CampaignPlan
from data_tool.sales import BusinessData
from gateway import MAX_MODEL_TOKENS, Gateway
from knowledge_runtime import KnowledgeRefresh
from data_tool.query_scope import is_month
from rag_tool.knowledge import SupportKnowledge
from session import DEFAULT_SESSION_DB, SessionStore, safe_tool_arguments
from data_tool.waybills import read_waybills
from wiki_tool import PolicyWiki

DEFAULT_MODEL = "anthropic/openai/gpt-6.2-sol"
DEFAULT_CUSTOMER = "customer-alice"  # Local fixture identity, not OS authentication.

HELP = """/sales 对象 YYYY-MM [地区=华东] [门店=E1] [指标=净销量] [对比=同比|环比|YYYY-MM] [分析=原因]
/sales 不调用模型；对象可用 SKU、商品、品类或个人别名。含空格请加引号。
/campaign 活动 [YYYY]    活动外卖实绩，默认今年，先展示计划再自动执行，不调用模型
/define 术语或指标    /catalog 商品品类    /knowledge 知识资产
/alias 别名 SKU或品类    /unalias 别名    /aliases 查看词典
/resume 恢复最近的会话    /new 新会话
/trace 查看当前会话最近一问的执行轨迹（只读）
/approve 批准待执行查询    /deny 拒绝待执行查询
/retry 重试自然语言问题    /reset 清空会话（保留词典）    /quit 退出"""


def parse_sales(text: str) -> Intent:
    tokens = shlex.split(text)
    if len(tokens) < 2 or not tokens[0] or not is_month(tokens[1]):
        raise ValueError("用法：/sales 对象 YYYY-MM [地区=华东] [门店=E1] [指标=净销量] [对比=同比] [分析=原因]")
    subject, period, *options = tokens
    fields = {}
    options_map = {"地区": "region", "门店": "store", "指标": "metric", "对比": "comparison", "分析": "kind"}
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
                  metrics=(metric,) if metric else None, store=fields.get("store"),
                  analysis_breakdown="region" if kind == "原因" else None)


def catalog(data: BusinessData) -> str:
    lines = [f"{len(data.products)} 个 SKU｜{len(data.categories)} 个品类｜{len(data.periods)} 个自然月文件"]
    if data.periods:
        lines.append(f"月份文件：{min(data.periods)} 至 {max(data.periods)}。有文件不代表每款商品覆盖完整。")
    lines.append("门店：" + "、".join(f"{store}（{region}）" for store, region in data.stores.items()))
    assigned = set()
    for name, members in data.categories.items():
        lines.append(f"{name}：" + "、".join(f"{data.products[sku].name}（{sku}）" for sku in members))
        assigned.update(members)
    for sku, product in data.products.items():
        if sku not in assigned:
            lines.append(f"{product.name}（{sku}）")
    return "\n".join(lines)


def knowledge(data: BusinessData) -> str:
    lines = ["【业务术语】", *(f"{term}：{text}" for term, text in data.business_terms.items()), "【指标】"]
    lines.extend(f"{metric.name}：{metric.definition}" for metric in data.metrics.values())
    lines.append("【表使用指南】")
    for asset, (grain, keys, coverage, limits) in data.tables.items():
        lines.append(f"{asset}｜粒度：{grain}｜键：{keys}｜覆盖：{coverage}｜{limits}")
    lines.append("【数据源能力目录】")
    lines.extend(json.dumps(source.describe(), ensure_ascii=False) for source in data.sales_sources)
    lines.append("【分析框架】")
    lines.extend(f"{name}：{steps}。{limits}" for name, steps, limits in data.frameworks.values())
    return "\n".join(lines)


def command(agent: Agent, text: str) -> Reply | None:
    name, *rest = text.split(maxsplit=1)
    args = rest[0] if rest else ""
    if name == "/sales":
        return agent.submit(parse_sales(args))
    if name == "/campaign":
        parts = shlex.split(args)
        if not 1 <= len(parts) <= 2 or not parts[0] or (len(parts) == 2 and not is_month(f"{parts[1]}-01")):
            raise ValueError("用法：/campaign 活动 [YYYY]，例如 /campaign 秋奶")
        year = int(parts[1]) if len(parts) == 2 else date.today().year
        return agent.submit_campaign(CampaignPlan(parts[0], year))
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


def session_command(agent: Agent, model: Gateway, text: str) -> Reply:
    name, *args = text.split(maxsplit=1)
    store = model.sessions
    if name in ("/resume", "/retry", "/approve", "/deny", "/trace") and args:
        return Reply("needs_input", f"请直接输入 {name}，不需要参数。")
    if name in ("/new", "/reset"):
        model.session_id = uuid4().hex[:12]
        agent.reset()
        return Reply("complete", "已建立新会话。")
    try:
        saved = store.latest() if name == "/resume" else store.get(model.session_id)
        if saved is None:
            return Reply("needs_input", "没有可恢复的会话。")
        key = saved.config["configurable"]["thread_id"]
        payload = store.request(saved)
        model.validate_saved_session(saved)
        previous = Intent.parse(payload["previous"]) if payload.get("previous") else None
    except IntentError as exc:
        return Reply("needs_input", str(exc))
    except (OSError, sqlite3.Error, ValueError) as exc:
        return Reply("error", f"读取会话检查点异常（{type(exc).__name__}），本次未完成。")
    if name == "/retry":
        values = saved.checkpoint["channel_values"]
        reply = values.get("reply") if "__start__" not in values else None
        if reply is not None and reply.status == "error":
            # A terminal failure can be retried explicitly as a fresh, unapproved attempt.
            agent.previous = previous
            return agent.ask(payload["question"])
    if name == "/trace":
        return model.resume(payload, lambda action: agent.query_for_resume(action, previous), data=agent.data,
                            trace_tools=agent.on_tool_round, show_model_plan=agent.on_model_plan, trace_history=True)
    if name == "/resume":
        if payload.get("model") != model.model:
            return Reply("needs_input", "最近的会话使用另一模型；请用相同模型启动后再恢复。")
        model.session_id = key
        agent.reset()
        for question, reply in store.history(saved):
            print(f"[历史] 你：{question}")
            if reply:
                print(f"[{reply.status}]\n{reply.text}")
    try:
        reply = model.resume(payload, lambda action: agent.query_for_resume(action, previous),
                             data=agent.data, trace_tools=agent.on_tool_round, show_model_plan=agent.on_model_plan,
                             decision=True if name == "/approve" else False if name == "/deny" else None,
                             aliases=agent.aliases)
    except IntentError as exc:
        return Reply("needs_input", str(exc))
    except ModelError as exc:
        return model_error_reply(exc)
    if reply.status != "awaiting_approval":
        agent.previous = store.previous(store.get(key))
    return reply


def main() -> None:
    parser = argparse.ArgumentParser(description="本地销售问数和客服知识查询")
    parser.add_argument("--model", default=os.environ.get("BASE_AGENT_MODEL") or DEFAULT_MODEL,
                        help=f"覆盖默认模型（{DEFAULT_MODEL}）")
    parser.add_argument("--offline", action="store_true", help="只启用离线命令，不加载模型或客服身份")
    parser.add_argument("--session-db", type=Path, default=DEFAULT_SESSION_DB, help="本地会话检查点数据库")
    parser.add_argument("--customer", help=f"覆盖默认本地客户身份（{DEFAULT_CUSTOMER}，不是登录认证）")
    parser.add_argument("--rag-config", type=Path, help="本地 RAG 切片、召回和重排参数 JSON")
    parser.add_argument("--require-approval", action="store_true", help="在线查询经营实绩前暂停等待批准（默认自动执行）")
    parser.add_argument("--max-model-tokens", type=int, default=MAX_MODEL_TOKENS,
                        help="每个问题的模型 token 预算（不计缓存读取；默认 %(default)s）")
    args = parser.parse_args()
    if args.max_model_tokens <= 0:
        parser.error("--max-model-tokens 必须是正整数。")
    online = bool(args.model and not args.offline)
    if not online and (args.rag_config or args.customer):
        parser.error("客服问答需要配置在线模型；离线检索请运行 python -m rag_tool 或 python -m wiki_tool。")
    try:
        data = BusinessData()
    except (OSError, ValueError, csv.Error, sqlite3.Error) as exc:
        parser.exit(1, f"[error]\n无法加载业务数据：{exc}\n")
    sessions = support = model = refresh = None
    try:
        if online:
            customer = DEFAULT_CUSTOMER if args.customer is None else args.customer
            try:
                support = SupportKnowledge.open_prebuilt(args.rag_config, allow_unavailable=True)
                waybills = read_waybills(data.facts_root)
                wiki = PolicyWiki(allow_unavailable=True,
                                  verification_cache=args.session_db.with_name("wiki-verified.json"))
            except (OSError, ValueError) as exc:
                parser.exit(1, f"[error]\n无法加载客服资料：{exc}\n")
            if customer and not any(item.owner == customer for item in waybills.values()):
                parser.error("客服数据中没有当前配置的客户身份。")
            model = Gateway(args.model, catalog=data.intent_catalog(), support=support, customer=customer or None,
                            policy_wiki=wiki, waybill_root=data.facts_root)
            refresh = KnowledgeRefresh(support, wiki, lambda text: print(text, file=sys.stderr, flush=True))
            refresh.start()
        if getattr(model, "sessions", False) is None:
            try:
                sessions = SessionStore(args.session_db)
            except (OSError, sqlite3.Error) as exc:
                parser.exit(1, f"[error]\n无法打开会话数据库：{exc}\n")
            model.sessions = sessions
            model.session_id = uuid4().hex[:12]
            model.requires_approval = args.require_approval
            model.model_token_limit = args.max_model_tokens
            print("用 /resume 恢复最近的会话。", flush=True)
        agent = Agent(model, data)
        agent.on_plan = lambda plan: print(plan.render(), flush=True)
        tool_rounds: list[int] = []

        def show_model_plan(steps: tuple[str, ...], updated: bool) -> None:
            heading = "[更新执行计划]" if updated else "[执行计划]"
            print("\n".join([heading, *(f"{i}. {step}" for i, step in enumerate(steps, 1))]), flush=True)

        def show_tool_round(turn: int, calls: dict[str, dict], rejected: bool) -> None:
            tool_rounds.append(len(calls))
            suffix = "（本批未执行）" if rejected else ""
            lines = [f"[模型第 {turn} 轮] {len(calls)} 个工具请求{suffix}"]
            lines.extend(f"  {name} {json.dumps(safe_tool_arguments(name, params), ensure_ascii=False)}"
                         for name, params in calls.items())
            print("\n".join(lines), flush=True)

        agent.on_model_plan = show_model_plan
        agent.on_tool_round = show_tool_round
        print(f"{'自然语言 + 离线命令' if model else '离线命令'}｜/help 查看用法")
        if support:
            print("本地测试环境，不接入实际运单。请勿输入真实运单号、手机号或地址。")
        awaiting_approval = False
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
            tool_rounds.clear()
            if refresh is not None:
                refresh.lock.acquire()
            try:
                name = question.split(maxsplit=1)[0]
                if name == "/trace":
                    reply = (session_command(agent, model, question) if sessions is not None
                             else Reply("needs_input", "离线模式没有 Agent 执行轨迹。"))
                elif awaiting_approval and question not in ("/approve", "/deny"):
                    reply = Reply("awaiting_approval", "本会话正在等待审批；请用 /approve、/deny、/trace 或 /quit。")
                elif sessions is not None and name in ("/resume", "/new", "/reset", "/approve", "/deny"):
                    reply = session_command(agent, model, question)
                elif question == "/retry" or not question.startswith("/"):
                    print("正在处理，可按 Ctrl+C 中断。", flush=True)
                    if question == "/retry" and sessions is not None and sessions.get(model.session_id) is not None:
                        reply = session_command(agent, model, "/retry")
                    else:
                        reply = agent.retry() if question == "/retry" else agent.ask(question)
                else:
                    reply = command(agent, question) or Reply("needs_input", "未知命令。使用 /help 查看用法。")
            except KeyboardInterrupt:
                print("\n已中断。可用 /retry 重试未完成的自然语言问题，或用 /reset 清空。")
                continue
            except (IntentError, ValueError) as exc:
                reply = Reply("needs_input", str(exc))
            except ModelError as exc:
                reply = model_error_reply(exc)
            except Exception as exc:
                reply = Reply("error", f"执行命令异常（{type(exc).__name__}），本次未完成。")
            finally:
                if refresh is not None:
                    refresh.lock.release()
            if name != "/trace":
                awaiting_approval = reply.status == "awaiting_approval"
            if tool_rounds:
                print(f"[工具汇总] {len(tool_rounds)} 轮提交工具，共 {sum(tool_rounds)} 个请求。")
            print(f"[{reply.status}]\n{reply.text}")
    finally:
        if refresh is not None:
            refresh.close()
        if sessions is not None:
            sessions.close()
        if support is not None:
            support.close()
        data.db.close()


if __name__ == "__main__":
    main()
