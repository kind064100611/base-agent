"""Opt-in local state for one writer per profile. Not an authentication boundary."""
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from agent import Agent, Intent, ModelError


class Profile:
    def __init__(self, directory: Path, name: str, agent: Agent):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", name):
            raise ValueError("档案名须为 1 至 40 个英文字母、数字、下划线或连字符。")
        self.path = directory / f"{name}.json"
        self.agent = agent
        source = Path(__file__).resolve().parent
        digest = sha256(agent.data.revision().encode())
        for file in ("agent.py", "data.py", "query_scope.py", "gateway.py", "main.py"):
            digest.update(sha256((source / file).read_bytes()).digest())
        self.revision = digest.hexdigest()

    def load(self) -> list[str]:
        try:
            state = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        if not isinstance(state, dict) or state.get("version") != 1 or not isinstance(state.get("aliases"), dict):
            raise ValueError("本地档案格式不受支持。")
        notes = []
        valid = {}
        for label, target in state["aliases"].items():
            if (label == label.casefold() and not self.agent.alias_problem(label) and isinstance(target, str)
                    and (target in self.agent.data.products or target in self.agent.data.categories)):
                valid[label] = target
            else:
                notes.append(f"本地词典条目「{label}」已失效，未载入。")
        if state.get("revision") == self.revision:
            try:
                previous = Intent.parse(state["previous"]) if state.get("previous") is not None else None
            except ModelError as exc:
                raise ValueError("本地档案中的会话状态无效。") from exc
            pending = state.get("pending")
            if pending is not None and not isinstance(pending, str):
                raise ValueError("本地档案中的待重试问题无效。")
            self.agent.previous, self.agent.pending = previous, pending
            if previous or pending:
                notes.append("已恢复本地会话；有未完成的问题可用 /retry。")
        elif state.get("previous") or state.get("pending"):
            notes.append("数据或查询规则已更新，未恢复旧会话和待重试请求。")
        self.agent.aliases = valid
        return notes

    def save(self) -> None:
        state = {"version": 1, "revision": self.revision, "aliases": self.agent.aliases,
                 "previous": asdict(self.agent.previous) if self.agent.previous else None,
                 "pending": self.agent.pending}
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        temp = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent, delete=False) as handle:
                temp = Path(handle.name)
                json.dump(state, handle, ensure_ascii=False)
            os.replace(temp, self.path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
