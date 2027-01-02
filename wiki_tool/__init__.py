"""Local, date- and ACL-scoped lookups of reviewed policy wiki pages."""
from datetime import date
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from types import MappingProxyType

from . import compiler
from .compiler import (MANIFEST, POLICY_SOURCE, ROOT, SOURCE_ROOT, WIKI_SOURCE, Page, Release, digest, manifest_bytes,
                       publication_digest, read)
from .schema import ReleaseManifest, iso_day

__all__ = ["PolicyWiki", "ROOT"]

_CHANGED = "Wiki 发布快照、词条或政策来源已变更，请重新查证。"
_BAD_RELEASE = "Wiki 发布快照与词条或政策来源不匹配，请核对并重新发布。"
Stamp = tuple[int, int, int, int, int] | None


class _StaleRelease(ValueError):
    """A valid reviewed catalogue no longer matches its source files."""


def _stamp(path: Path) -> Stamp:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ValueError(f"Wiki 文件不可用：{path.name}。") from exc
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class PolicyWiki:
    def __init__(self, root: Path = ROOT, *, source_root: Path = SOURCE_ROOT, allow_unavailable: bool = False,
                 verification_cache: Path | None = None):
        self.root = Path(root)
        self._verification_cache = verification_cache
        self._manifest_path = self.root / MANIFEST
        self._publication_path = Path(source_root) / "publication.csv"
        self._policy_path = Path(source_root) / "policy.md"
        self._pages_dir = self.root / "pages"
        self._pages_stamp: Stamp = None
        self._page_paths: tuple[Path, ...] = ()
        self._hash_cache: dict[Path, tuple[Stamp, str, bool]] = {}
        self._lock = RLock()
        self._release: Release | None = None
        self._approved: dict[Path, Stamp] = {}
        self._observed: dict[Path, Stamp] = {}
        self._candidate_state: dict[Path, str | Stamp] = {}
        self._startup_candidate = False
        self.unavailable_reason: str | None = None
        try:
            self._observed = self._snapshot()
            self._open(self._observed)
        except ValueError as exc:
            self._startup_candidate = isinstance(exc, _StaleRelease)
            self.unavailable_reason = str(exc)
            if not allow_unavailable:
                raise

    @property
    def ready(self) -> bool:
        return self._release is not None and self.unavailable_reason is None

    def _snapshot(self) -> dict[Path, Stamp]:
        pages_stamp = _stamp(self._pages_dir)
        if pages_stamp != self._pages_stamp:
            try:
                paths = tuple(sorted(self._pages_dir.glob("*.md")))
            except OSError as exc:
                raise ValueError("Wiki 词条目录不可用。") from exc
            for removed in set(self._page_paths).difference(paths):
                self._hash_cache.pop(removed, None)
            self._page_paths, self._pages_stamp = paths, pages_stamp
        return {path: _stamp(path) for path in (self._manifest_path, self._policy_path,
                                                self._publication_path, *self._page_paths)}

    def _checksum(self, path: Path, stamp: Stamp) -> str:
        cached = self._hash_cache.get(path)
        if cached is None or cached[0] != stamp:
            try:
                content = read(path)
                checksum = publication_digest(content) if path == self._publication_path else digest(content)
                cached = stamp, checksum, True
            except ValueError as exc:
                cached = stamp, str(exc), False
            self._hash_cache[path] = cached
        if not cached[2]:
            raise ValueError(cached[1])
        return cached[1]

    def _source_state(self, path: Path, stamp: Stamp) -> str | Stamp:
        try:
            return self._checksum(path, stamp)
        except ValueError:
            return stamp

    def _verified_paths(self, snapshot: dict[Path, Stamp]) -> set[Path]:
        cache = self._verification_cache
        if cache is None:
            return set()
        try:
            records = json.loads(cache.read_bytes())
        except (OSError, ValueError):
            return set()
        if not isinstance(records, dict):
            return set()
        matches = {path for path, stamp in snapshot.items()
                   if stamp is not None and records.get(str(path.absolute())) == list(stamp)}
        return matches if self._manifest_path in matches else set()

    def _remember_verified(self, snapshot: dict[Path, Stamp]) -> None:
        cache = self._verification_cache
        if cache is None:
            return
        # Local acceleration only; the reviewed manifest is loaded independently each time.
        records = {str(path.absolute()): stamp for path, stamp in snapshot.items() if stamp is not None}
        temp = None
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=cache.parent, delete=False) as handle:
                temp = Path(handle.name)
                handle.write(manifest_bytes(records))
            temp.replace(cache)
        except OSError:
            if temp is not None:
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    pass

    def _open(self, snapshot: dict[Path, Stamp]) -> None:
        approved = read(self._manifest_path)
        try:
            document = json.loads(approved)
            manifest = ReleaseManifest.model_validate(document)
            if manifest_bytes(document) != approved:
                raise ValueError("Wiki 发布文件格式不符。")
        except ValueError as exc:
            raise ValueError(_BAD_RELEASE) from exc
        files = {self.root / path: checksum for path, checksum in manifest.pages.items()}
        if files.keys() != set(self._page_paths):
            raise _StaleRelease(_BAD_RELEASE)
        verified = self._verified_paths(snapshot)
        inputs = {path: manifest.inputs[path.name] for path in (self._policy_path, self._publication_path)}
        files.update(inputs)
        for path in verified.intersection(files):
            self._hash_cache[path] = snapshot[path], files[path], True
        for path, checksum in inputs.items():
            if path in verified:
                continue
            try:
                actual = self._checksum(path, snapshot[path])
            except ValueError as exc:
                raise _StaleRelease(str(exc)) from exc
            if actual != checksum:
                raise _StaleRelease(_BAD_RELEASE)
        pages = []
        for relative_path, item in manifest.catalog.items():
            path = self.root / relative_path
            checksum = files[path]
            if path not in verified:
                try:
                    raw = read(path)
                except ValueError as exc:
                    raise _StaleRelease(str(exc)) from exc
                actual = digest(raw)
                self._hash_cache[path] = snapshot[path], actual, True
                if actual != checksum:
                    raise _StaleRelease(_BAD_RELEASE)
            pages.append(Page(item.meta, relative_path, checksum, item.links, item.originals))
        if self._snapshot() != snapshot:
            raise ValueError(_CHANGED)
        self._release = Release(approved, tuple(pages), MappingProxyType(files), manifest.introduction)
        self._approved = snapshot
        if verified != snapshot.keys():
            self._remember_verified(snapshot)

    def _check_loaded(self, snapshot: dict[Path, Stamp]) -> Release:
        release = self._release
        if release is None:
            raise ValueError(self.unavailable_reason or _BAD_RELEASE)
        manifest = self._manifest_path
        if snapshot[manifest] != self._approved[manifest]:
            raise ValueError(_CHANGED)
        if snapshot.keys() != self._approved.keys():
            raise _StaleRelease(_CHANGED)
        if snapshot != self._approved:
            for path, checksum in release.files.items():
                if snapshot[path] == self._approved[path]:
                    continue
                try:
                    actual = self._checksum(path, snapshot[path])
                except ValueError as exc:
                    raise _StaleRelease(str(exc)) from exc
                if actual != checksum:
                    raise _StaleRelease(_CHANGED)
            if self._snapshot() != snapshot:
                raise ValueError(_CHANGED)
            self._approved = snapshot
        return release

    def _validate_candidate(self, snapshot: dict[Path, Stamp]) -> None:
        # Candidate validation can diagnose necessary edits but never writes a release.
        state = {path: self._source_state(path, stamp) for path, stamp in snapshot.items()
                 if path != self._manifest_path}
        if state != self._candidate_state:
            self._candidate_state = state
            try:
                compiler.compile_release(self.root, self._policy_path.parent)
            except ValueError as exc:
                self.unavailable_reason = str(exc)

    def refresh_if_changed(self) -> bool:
        """At a request boundary, reopen a reviewed release or check a changed source candidate once."""
        with self._lock:
            try:
                snapshot = self._snapshot()
            except ValueError as exc:
                self.unavailable_reason = str(exc)
                return False
            startup_candidate, self._startup_candidate = self._startup_candidate, False
            if snapshot == self._observed:
                if startup_candidate:
                    self._validate_candidate(snapshot)
                if snapshot == self._approved:
                    self.unavailable_reason = None
                return self.ready
            self._observed = snapshot
            try:
                if self._release is None or snapshot[self._manifest_path] != self._approved[self._manifest_path]:
                    self._open(snapshot)
                else:
                    self._check_loaded(snapshot)
                    self._remember_verified(snapshot)
                self.unavailable_reason = None
                self._candidate_state = {}
            except ValueError as exc:
                self.unavailable_reason = str(exc)
                if isinstance(exc, _StaleRelease):
                    self._validate_candidate(snapshot)
            return self.ready

    def _visible(self, day: date, customer: str | None, tenant_id: str) -> dict[str, Page]:
        with self._lock:
            try:
                release = self._check_loaded(self._snapshot())
            except ValueError as exc:
                self.unavailable_reason = str(exc)
                raise
            if not self.ready:
                raise ValueError(self.unavailable_reason or _BAD_RELEASE)
        return {page.meta.wiki_id: page for page in release.pages
                if page.meta.tenant_id == tenant_id and page.meta.acl in ("public", customer)
                and page.meta.start <= day <= page.meta.end}

    def list_index(self, day: date, *, customer: str | None, tenant_id: str) -> list[dict]:
        visible = self._visible(day, customer, tenant_id)
        return [visible[wiki_id].index_entry() for wiki_id in sorted(visible)]

    def lookup(self, wiki_id: str, day: date, *, customer: str | None, tenant_id: str) -> dict | None:
        with self._lock:
            visible = self._visible(day, customer, tenant_id)
            page = visible.get(wiki_id)
            if page is None:
                return None
            introduction = self._release.introduction
        meta = page.meta
        return {
            **meta.model_dump(include={"wiki_id", "title", "version", "effective_from", "effective_to",
                                       "status", "tenant_id", "acl"}),
            "as_of": day.isoformat(),
            "source_uri": f"{WIKI_SOURCE}/{page.relative_path}",
            "page_hash": page.page_hash,
            "introduction": introduction,
            "sections": [{"source_uri": f"{POLICY_SOURCE}#{original.source_id}",
                          "heading": " > ".join(meta.source_path(source)),
                          "checksum": source.checksum, "version": original.version, "text": original.text}
                         for source, original in zip(meta.sources, page.originals, strict=True)],
            "links": [link for link in page.links if link in visible],
        }

    def validate_receipt(self, receipt: dict, *, customer: str | None, tenant_id: str) -> None:
        if not isinstance(receipt, dict) or not isinstance(receipt.get("wiki_id"), str):
            raise ValueError("Wiki 回执无效。")
        day = iso_day(receipt.get("as_of"))
        expected = self.lookup(receipt["wiki_id"], day, customer=customer, tenant_id=tenant_id)
        if expected != receipt:
            raise ValueError("Wiki 回执已失效、内容不符或无权访问，请重新查证。")
