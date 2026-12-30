"""Refresh published knowledge outside agent questions and tool calls."""
from threading import Event, Lock, Thread
from typing import Callable

from rag_tool.models import RAGSetupError


class KnowledgeRefresh:
    def __init__(self, help_store, policy_store, notify: Callable[[str], None]):
        self.lock = Lock()
        self._stop = Event()
        self._notify = notify
        self._backends = (
            ("帮助 RAG", help_store, "帮助索引不可用；可运行 python -m rag_tool build。"),
            ("政策 Wiki", policy_store, "没有可用的政策发布快照；请审核并发布新版本。"),
        )
        self._ready = {}
        self._worker = Thread(target=self._watch, name="knowledge-refresh", daemon=True)

    def start(self) -> None:
        self._refresh()
        self._worker.start()

    def _refresh(self) -> None:
        for name, store, unavailable in self._backends:
            try:
                store.refresh_if_changed()
            except (OSError, ValueError, RAGSetupError):
                # Each store keeps a stale or missing snapshot out of tool use.
                ready = False
            else:
                ready = store.ready
            if ready != self._ready.get(name):
                if not ready:
                    self._notify(unavailable)
                elif name in self._ready:
                    self._notify(f"{name} 已加载新的可用快照。")
                self._ready[name] = ready

    def _watch(self) -> None:
        while not self._stop.wait(1):
            # A request, including review, sees one generation per backend.
            if self.lock.acquire(blocking=False):
                try:
                    self._refresh()
                finally:
                    self.lock.release()

    def close(self) -> None:
        self._stop.set()
        if self._worker.is_alive():
            self._worker.join()
