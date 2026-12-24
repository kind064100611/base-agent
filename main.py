"""Interactive local demo. Only use synthetic or non-sensitive inputs."""
import argparse
import os

from agent import Agent
from data import DEMO_DATE, DemoData
from gateway import Gateway


def main() -> None:
    parser = argparse.ArgumentParser(description="本地门店销售问数 Demo（合成数据）")
    parser.add_argument("--model", default=os.environ.get("BASE_AGENT_MODEL"), help="代理 /v1/models 中的完整模型 ID")
    args = parser.parse_args()
    if not args.model:
        parser.error("请用 --model 或 BASE_AGENT_MODEL 选择代理中的模型。")
    agent = Agent(Gateway(args.model), DemoData())
    print(f"合成营业数据｜演示日期 {DEMO_DATE}｜/retry 重试 /reset 清空 /quit 退出")
    while True:
        try:
            question = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if question == "/quit":
            return
        if question == "/reset":
            agent.reset()
            print("已清空本次会话。")
        elif question:
            try:
                print("正在处理，可按 Ctrl+C 中断。", flush=True)
                reply = agent.retry() if question == "/retry" else agent.ask(question)
                print(f"[{reply.status}]\n{reply.text}")
            except KeyboardInterrupt:
                print("\n已中断。可用 /retry 从最近完成的步骤继续，或 /reset 清空。")


if __name__ == "__main__":
    main()
