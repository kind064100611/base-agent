"""Local customer-support retrieval. No network, real tracking, or payout operations."""
import csv
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import Annotated, Literal
import unicodedata

import apsw
import sqlite_vec
from pydantic import BaseModel, ConfigDict, Field, model_validator

from data_tool.layout import DEFAULT_DATA, DEFAULT_HELP_ROOT

from .chunks import Offsets, Section, parse_sections, section_paths, semantic_chunks
from .models import MODELS, NeuralSearch, RAGSetupError

PROJECT_ROOT = DEFAULT_DATA.parent
ROOT = DEFAULT_HELP_ROOT
HELP_SOURCE = (ROOT / "help.md").relative_to(PROJECT_ROOT).as_posix()
DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.json")
DEFAULT_INDEX_PATH = PROJECT_ROOT / ".business-state" / "help-rag.sqlite3"
DEFAULT_TENANT = "logistics"
BUILD_HINT = "请运行 python -m rag_tool build。"
Collection = Literal["help"]
MAX_SEARCH_QUERIES = 3
MAX_SEARCH_QUERY_LENGTH = 240
INITIAL_WINDOW = 3
MAX_SECTION_READ = 3
# Chinese runs are indexed as overlapping bigrams; Latin words and codes stay intact.
RUNS = re.compile(r"[\u3400-\u9fff]+|[a-z0-9]+")


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ChunkConfig(Config):
    # Leave room for special tokens in the 512-token embedding model.
    chunk_size: Annotated[int, Field(strict=True, ge=30, le=500)]
    overlap: Annotated[int, Field(strict=True, ge=0)]

    @model_validator(mode="after")
    def validate_overlap(self):
        if self.overlap >= self.chunk_size - self.chunk_size // 3:
            raise ValueError("overlap 必须小于为标题预留空间后的正文切片上限。")
        return self


class RAGConfig(Config):
    help: ChunkConfig
    recall_k: Annotated[int, Field(ge=1, le=60)]
    min_score: Annotated[float, Field(ge=0, le=1)]
    lexical_weight: Annotated[float, Field(gt=0, lt=1)]
    rrf_k: Annotated[int, Field(ge=1, le=120)]


def load_config(config_path: Path | None = None) -> RAGConfig:
    defaults = RAGConfig.model_validate_json(DEFAULT_CONFIG_PATH.read_bytes())
    if config_path is None:
        return defaults
    overrides = json.loads(config_path.read_bytes())
    if not isinstance(overrides, dict):
        raise ValueError("RAG 配置必须是 JSON 对象。")
    values = defaults.model_dump()
    if isinstance(overrides.get("help"), dict):
        overrides["help"] = values["help"] | overrides["help"]
    return RAGConfig.model_validate(values | overrides)


class Document(Config):
    id: Annotated[str, Field(pattern=r"^[a-z0-9-]+$")]
    topic: Annotated[str, Field(min_length=1)]
    collection: Collection
    title: Annotated[str, Field(min_length=1)]
    version: Annotated[str, Field(min_length=1)]
    valid_from: date
    valid_to: date | None = None
    aliases: tuple[str, ...] = ()
    sections: tuple[Section, ...] = ()
    acl: Annotated[str, Field(pattern=r"^(public|customer-[a-z]+)$")] = "public"
    tenant_id: Annotated[str, Field(pattern=r"^[a-z0-9-]+$")] = DEFAULT_TENANT
    language: Annotated[str, Field(min_length=1)] = "zh-CN"
    content_type: Literal["help", "api", "example", "incident"] | None = None
    source: str = ""
    mime_type: str = "application/json"
    document_hash: str = ""


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: Document
    parent_id: str
    chunk_index: int
    heading_path: tuple[str, ...]
    text: str
    checksum: str
    title: str

    def section_metadata(self) -> dict:
        doc = self.doc
        return {"document_id": doc.id, "document_version": doc.version,
                "parent_id": self.parent_id, "title_path": list(self.heading_path), "source_uri": doc.source,
                "effective_at": str(doc.valid_from), "expires_at": str(doc.valid_to) if doc.valid_to else None,
                "tenant_id": doc.tenant_id, "acl": doc.acl, "language": doc.language,
                "content_type": doc.content_type or doc.collection, "mime_type": doc.mime_type,
                "document_hash": doc.document_hash, "topic": doc.topic}

    def chunk_metadata(self) -> dict:
        return {"chunk_id": self.id, "chunk_index": self.chunk_index, "checksum": self.checksum}

    def metadata(self) -> dict:
        return {**self.section_metadata(), **self.chunk_metadata()}


def normalized(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def tokens(text: str) -> list[str]:
    return [term for run in RUNS.findall(normalized(text))
            for term in ([run[i:i+2] for i in range(len(run) - 1)] if len(run) > 1 and ord(run[0]) > 127 else [run])]


PUBLICATION_COLUMNS = ["collection", "heading", "id", "topic", "version", "effective_at", "expires_at", "tenant_id", "acl"]


def read_publication(content: bytes) -> dict[str, dict]:
    """Read publication metadata; this table has no document text or retrieval instructions."""
    reader = csv.reader(StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
    if next(reader, None) != PUBLICATION_COLUMNS:
        raise ValueError("publication.csv 的发布元数据列不正确。")
    result = {}
    for row in reader:
        if not row or row[0].strip() != "help":
            continue
        if len(row) != len(PUBLICATION_COLUMNS):
            raise ValueError(f"publication.csv:{reader.line_num} 发布元数据字段不齐。")
        _, heading, key, topic, version, start, end, tenant, acl = (field.strip() for field in row)
        if not all((heading, key, topic, version, start, tenant, acl)) or heading in result:
            raise ValueError(f"publication.csv:{reader.line_num} 发布元数据无效或文章标题重复。")
        result[heading] = dict(id=key, topic=topic, version=version, valid_from=start,
                               valid_to=end or None, tenant_id=tenant, acl=acl)
    return result


def load_corpus(collection: Collection, content: bytes, published: dict[str, dict]) -> list[Document]:
    mime, sections = parse_sections(content.decode("utf-8-sig"), ".md")
    articles, paths = {}, {}
    for section in sections:
        path = section.node_path
        if len(path) < 2:
            continue  # File heading and preamble are not help articles.
        article_path = path[:2]
        title = article_path[-1][0]
        if paths.setdefault(title, article_path) != article_path:
            raise ValueError(f"{collection}.md 中有重名文章：{title}。")
        articles.setdefault(title, []).append(section.model_copy(update={
            "node_path": path[2:], "parents": section.parents[2:],
            "heading": section.heading if len(path) > 2 else "正文",
        }))
    if articles.keys() != published.keys():
        mismatch = sorted(articles.keys() ^ published.keys())
        raise ValueError(f"{collection}.md 文章与发布元数据不匹配：{'、'.join(mismatch)}。")

    docs = []
    for title, body in articles.items():
        fields = published[title]
        identity = {"heading": title, "publication": fields, "sections": [section.model_dump(mode="json") for section in body]}
        digest = sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        docs.append(Document(title=title, collection=collection, sections=tuple(body), mime_type=mime,
                             source=f"{HELP_SOURCE}#{fields['id']}", document_hash=digest, **fields))
    return docs


def _parent_sections(doc: Document):
    for node_path, section in section_paths(doc.sections):
        anchor = sha256(json.dumps(node_path, ensure_ascii=False).encode()).hexdigest()[:16]
        yield f"{doc.id}:{anchor}", section


def chunks(doc: Document, config: ChunkConfig, offsets: Offsets):
    for parent_id, section in _parent_sections(doc):
        path = (doc.title, *section.display_path)
        # Keep the full heading path in metadata. Search text reserves room for body tokens.
        heading = " ".join((*reversed(path), *doc.aliases))
        heading_tokens = offsets(heading)
        limit = config.chunk_size // 3
        indexed_title = heading[:heading_tokens[limit - 1][1]] if len(heading_tokens) > limit else heading
        body_size = config.chunk_size - len(offsets(indexed_title + "\n"))
        for index, text in enumerate(semantic_chunks(section.body, body_size, offsets, overlap=config.overlap)):
            checksum = sha256(text.encode()).hexdigest()
            yield Chunk(f"{parent_id}:{index}:{checksum}", doc, parent_id, index, path, text, checksum, indexed_title)


Stamp = tuple[str, int, int, int, int, int]


def _stamp(path: Path) -> Stamp:
    stat = path.stat()
    return str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _source_paths(root: Path, config_path: Path | None) -> dict[str, Path]:
    paths = {"help": (root / "help.md").absolute(), "publication": (root / "publication.csv").absolute(),
             "defaults": DEFAULT_CONFIG_PATH}
    if config_path is not None:
        paths["overrides"] = config_path.absolute()
    return paths


def _stamps(paths: dict[str, Path]) -> dict[str, Stamp]:
    return {key: _stamp(path) for key, path in paths.items()}


def _publication_hash(published: dict[str, dict]) -> str:
    return sha256(json.dumps(published, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class _Manifest(Config):
    # Version 1 snapshots embed the old help source URI in each document.
    version: Literal[2]
    tenant_id: str
    models: dict[str, tuple[str, str]]
    config: RAGConfig
    help_hash: str
    publication_hash: str
    stamps: dict[str, Stamp]


class _Snapshot:
    def __init__(self, db: apsw.Connection, manifest: _Manifest, documents: list[Document], parts: list[Chunk]):
        self.db, self.manifest, self.documents = db, manifest, documents
        self.chunks = {part.id: part for part in parts}
        self.row_ids = list(self.chunks)
        self.sections: dict[str, list[Chunk]] = {}
        for part in parts:
            self.sections.setdefault(part.parent_id, []).append(part)


def _load_vec(db: apsw.Connection) -> None:
    db.enableloadextension(True)
    try:
        db.loadextension(sqlite_vec.loadable_path())
    finally:
        db.enableloadextension(False)


def _compile(db: apsw.Connection, root: Path, config_path: Path | None, models: NeuralSearch | None,
             tenant_id: str) -> _Snapshot:
    paths = _source_paths(root, config_path)
    stamps = _stamps(paths)
    config = load_config(config_path)
    published = read_publication(paths["publication"].read_bytes())
    content = paths["help"].read_bytes()
    manifest = _Manifest(version=2, tenant_id=tenant_id, models=MODELS, config=config, help_hash=sha256(content).hexdigest(),
                         publication_hash=_publication_hash(published), stamps=stamps)
    docs = [doc for doc in load_corpus("help", content, published) if doc.tenant_id == tenant_id]
    if not docs:
        raise ValueError("当前租户的客服 Markdown 没有可索引的文章。")
    if len({doc.id for doc in docs}) != len(docs):
        raise ValueError("客服文档 ID 重复。")
    for doc in docs:
        if doc.valid_to is not None and doc.valid_to < doc.valid_from:
            raise ValueError(f"{doc.id} 的生效区间无效。")
    models = NeuralSearch() if models is None else models
    parts = [part for doc in docs for part in chunks(doc, config.help, models.offsets)]
    if len({part.id for part in parts}) != len(parts):
        raise ValueError("客服资料包含重复的切片 ID。")
    vectors = models.embed([f"{part.title}\n{part.text}" for part in parts])
    if len(vectors) != len(parts) or not vectors:
        raise ValueError("客服语料没有生成完整的向量索引。")
    _load_vec(db)
    with db:
        db.execute("CREATE TABLE manifest(data TEXT NOT NULL)")
        db.execute("INSERT INTO manifest VALUES (?)", (manifest.model_dump_json(),))
        db.execute("CREATE TABLE documents(data TEXT NOT NULL)")
        db.executemany("INSERT INTO documents VALUES (?)", ((doc.model_dump_json(exclude={"sections"}),) for doc in docs))
        db.execute("CREATE TABLE chunks(id TEXT NOT NULL UNIQUE, doc_id TEXT NOT NULL, parent_id TEXT NOT NULL, "
                   "chunk_index INTEGER NOT NULL, heading_path TEXT NOT NULL, body TEXT NOT NULL, "
                   "checksum TEXT NOT NULL, title TEXT NOT NULL)")
        db.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (
            (part.id, part.doc.id, part.parent_id, part.chunk_index, json.dumps(part.heading_path), part.text,
             part.checksum, part.title) for part in parts
        ))
        db.execute("CREATE VIRTUAL TABLE help USING fts5(id UNINDEXED, valid_from UNINDEXED, "
                   "valid_to UNINDEXED, acl UNINDEXED, topic UNINDEXED, title, body)")
        db.executemany("INSERT INTO help VALUES (?, ?, ?, ?, ?, ?, ?)", (
            (part.id, part.doc.valid_from.toordinal(), (part.doc.valid_to or date.max).toordinal(),
             part.doc.acl, part.doc.topic, " ".join(tokens(" ".join((*part.heading_path, *part.doc.aliases)))),
             " ".join(tokens(part.text))) for part in parts
        ))
        db.execute(f"CREATE VIRTUAL TABLE dense_help USING vec0(embedding float[{len(vectors[0])}] "
                   "distance_metric=cosine, valid_from integer, valid_to integer, acl text, topic text)")
        db.executemany("INSERT INTO dense_help(rowid, embedding, valid_from, valid_to, acl, topic) "
                       "VALUES (?, ?, ?, ?, ?, ?)", (
            (row_id, sqlite_vec.serialize_float32(vector), part.doc.valid_from.toordinal(),
             (part.doc.valid_to or date.max).toordinal(), part.doc.acl, part.doc.topic)
            for row_id, (part, vector) in enumerate(zip(parts, vectors, strict=True), 1)
        ))
    if _stamps(paths) != stamps:
        raise ValueError("构建期间帮助文档、发布信息或配置发生变化，请重试。")
    return _Snapshot(db, manifest, docs, parts)


def _read_snapshot(index_path: Path, tenant_id: str) -> _Snapshot:
    db = apsw.Connection(f"{index_path.as_uri()}?immutable=1", flags=apsw.SQLITE_OPEN_READONLY | apsw.SQLITE_OPEN_URI)
    try:
        _load_vec(db)
        (row,), = db.execute("SELECT data FROM manifest")
        manifest = _Manifest.model_validate_json(row)
        if manifest.tenant_id != tenant_id:
            raise ValueError("帮助索引的租户与当前配置不一致。")
        if manifest.models != MODELS:
            raise ValueError("帮助索引的模型版本与当前配置不一致。")
        docs = [Document.model_validate_json(row) for row, in db.execute("SELECT data FROM documents ORDER BY rowid")]
        by_id = {doc.id: doc for doc in docs}
        parts = [Chunk(key, by_id[doc_id], parent, index, tuple(json.loads(path)), text, checksum, title)
                 for key, doc_id, parent, index, path, text, checksum, title in db.execute("SELECT * FROM chunks ORDER BY rowid")]
        if not parts or not docs or any(doc.tenant_id != tenant_id for doc in docs):
            raise ValueError("帮助索引的文档或切片元数据不完整。")
        return _Snapshot(db, manifest, docs, parts)
    except BaseException:
        db.close()
        raise


def build_index(config_path: Path | None = None, root: Path = ROOT, *, index_path: Path = DEFAULT_INDEX_PATH,
                models: NeuralSearch | None = None, tenant_id: str = DEFAULT_TENANT) -> Path:
    """Compile help offline and publish a complete SQLite snapshot by atomic replacement."""
    index_path = index_path.absolute()
    temporary = None
    try:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=index_path.parent, prefix=f".{index_path.name}.", delete=False) as handle:
            temporary = Path(handle.name)
        db = apsw.Connection(str(temporary))
        try:
            built = _compile(db, root, config_path, models, tenant_id)
        finally:
            db.close()
        candidate = _read_snapshot(temporary, tenant_id)
        try:
            # Exercise both real indexes through the same read-only path as serving.
            candidate.db.execute("SELECT rowid FROM help WHERE help MATCH 'test' LIMIT 1").fetchone()
            (vector,), = candidate.db.execute("SELECT embedding FROM dense_help WHERE rowid = 1")
            if candidate.db.execute("SELECT rowid FROM dense_help WHERE embedding MATCH ? AND k = 1 ORDER BY distance",
                                    (vector,)).fetchone() is None:
                raise ValueError("帮助向量索引没有可读取的条目。")
        finally:
            candidate.db.close()
        if _stamps(_source_paths(root, config_path)) != built.manifest.stamps:
            raise ValueError("发布前帮助文档、发布信息或配置发生变化，请重试。")
        temporary.replace(index_path)
        return index_path
    except RAGSetupError:
        raise
    except Exception as exc:
        # Model backends, SQLite and source parsers use different exception types.
        raise RAGSetupError(f"帮助索引构建失败：{exc}") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class SupportKnowledge:
    def __init__(self, config_path: Path | None = None, root: Path = ROOT, *, models: NeuralSearch | None = None,
                 tenant_id: str = DEFAULT_TENANT):
        """Explicit in-memory build for callers supplying fixtures; production opens a release."""
        self._initialize(config_path, root, models, tenant_id, None)
        db = apsw.Connection(":memory:")
        try:
            self._snapshot = _compile(db, root, config_path, self._search_models(), tenant_id)
        except BaseException:
            db.close()
            raise
        self._checked_stamps = self._snapshot.manifest.stamps

    def _initialize(self, config_path, root, models, tenant_id, index_path):
        self.tenant_id, self.root = tenant_id, root
        self._config_path, self._index_path = config_path, index_path
        self._paths = _source_paths(root, config_path)
        self._models = models
        self._lock = RLock()
        self._snapshot: _Snapshot | None = None
        self._release_stamp: Stamp | None = None
        self._attempted_stamps: dict[str, Stamp] | None = None
        self._checked_stamps: dict[str, Stamp] = {}
        self._source_error: str | None = None
        self._open_error: str | None = None

    @classmethod
    def open_prebuilt(cls, config_path: Path | None = None, root: Path = ROOT, *, index_path: Path = DEFAULT_INDEX_PATH,
                      models: NeuralSearch | None = None, tenant_id: str = DEFAULT_TENANT,
                      allow_unavailable: bool = False) -> "SupportKnowledge":
        """Open a local release; never parse, split or embed the help corpus here."""
        self = cls.__new__(cls)
        self._initialize(config_path, root, models, tenant_id, index_path.absolute())
        try:
            self._open_release()
        except RAGSetupError:
            if not allow_unavailable:
                raise
        return self

    def _open_release(self, *, require_current: bool = False) -> bool:
        try:
            self._release_stamp = _stamp(self._index_path)
            snapshot = _read_snapshot(self._index_path, self.tenant_id)
        except (OSError, ValueError, apsw.Error, KeyError) as exc:
            self._open_error = f"帮助索引尚未就绪或无法读取。{BUILD_HINT}"
            raise RAGSetupError(self._open_error) from exc
        stamps = snapshot.manifest.stamps
        if require_current:
            try:
                stamps, error = self._check_sources(snapshot.manifest, stamps, None)
            except ValueError:
                error = "帮助索引来源不可用。"
            if error:
                snapshot.db.close()
                return False
        previous, self._snapshot = self._snapshot, snapshot
        self._checked_stamps, self._source_error, self._open_error = stamps, None, None
        if previous is not None:
            previous.db.close()
        return True

    def close(self) -> None:
        with self._lock:
            if self._snapshot is not None:
                self._snapshot.db.close()
                self._snapshot = None

    def _require_snapshot(self) -> _Snapshot:
        if self._snapshot is None:
            raise RAGSetupError(self._open_error or f"帮助索引尚未就绪。{BUILD_HINT}")
        return self._snapshot

    @property
    def ready(self) -> bool:
        with self._lock:
            try:
                self._validate_corpus("help")
            except ValueError:
                return False
            return True

    @property
    def db(self) -> apsw.Connection:
        return self._require_snapshot().db

    @property
    def config(self) -> RAGConfig:
        return self._require_snapshot().manifest.config

    @property
    def documents(self) -> list[Document]:
        return self._require_snapshot().documents

    @property
    def chunks(self) -> dict[str, Chunk]:
        return self._require_snapshot().chunks

    def _search_models(self) -> NeuralSearch:
        if self._models is None:
            self._models = NeuralSearch()
        return self._models

    def refresh_if_changed(self) -> bool:
        """Refresh only at an explicit boundary; a missing release must be built offline first."""
        with self._lock:
            if self._index_path is None or self.ready:
                return False
            try:
                release_stamp = _stamp(self._index_path)
            except FileNotFoundError:
                return False  # A missing release is never created by refresh.
            if release_stamp != self._release_stamp:
                try:
                    if self._open_release(require_current=self._snapshot is not None) and self.ready:
                        return True
                except RAGSetupError:
                    if self._snapshot is None:
                        raise
            if self._snapshot is None:
                return False  # Require a valid explicit publication on first use.
            try:
                stamps = _stamps(self._paths)
            except OSError as exc:
                raise RAGSetupError(f"帮助索引来源不可用。{BUILD_HINT}") from exc
            if stamps == self._attempted_stamps:
                return False
            self._attempted_stamps = stamps
            build_index(self._config_path, self.root, index_path=self._index_path, models=self._models,
                        tenant_id=self.tenant_id)
            if not self._open_release(require_current=True):
                raise RAGSetupError(f"帮助索引在发布后已失效。{BUILD_HINT}")
            return True

    def _validate_corpus(self, collection: Collection) -> None:
        if collection != "help":
            raise ValueError("RAG 仅检索帮助文档。")
        if self._snapshot is None:
            raise ValueError(self._open_error or f"帮助索引尚未就绪。{BUILD_HINT}")
        self._checked_stamps, self._source_error = self._check_sources(
            self._snapshot.manifest, self._checked_stamps, self._source_error)
        if self._source_error:
            raise ValueError(f"{self._source_error}{BUILD_HINT}")

    def _check_sources(self, manifest: _Manifest, previous: dict[str, Stamp], error: str | None
                       ) -> tuple[dict[str, Stamp], str | None]:
        try:
            stamps = _stamps(self._paths)
        except OSError as exc:
            raise ValueError(f"帮助索引来源不可用。{BUILD_HINT}") from exc
        if stamps != previous:
            baseline = manifest.stamps if error else previous
            error = None
            try:
                if (stamps["help"] != baseline.get("help")
                        and sha256(self._paths["help"].read_bytes()).hexdigest() != manifest.help_hash):
                    error = "帮助正文已变更。"
                elif (stamps["publication"] != baseline.get("publication")
                        and _publication_hash(read_publication(self._paths["publication"].read_bytes())) != manifest.publication_hash):
                    error = "帮助发布元数据已变更。"
                elif (any(stamps.get(key) != baseline.get(key) for key in ("defaults", "overrides"))
                        and load_config(self._config_path) != manifest.config):
                    error = "帮助检索配置已变更。"
            except (OSError, ValueError, csv.Error):
                error = "帮助索引来源不可用。"
            try:
                stable = _stamps(self._paths) == stamps
            except OSError:
                stable = False
            if not stable:
                raise ValueError(f"帮助索引来源在校验时变更或不可用。{BUILD_HINT}")
        return stamps, error

    def validate_retrieval(self, retrieval: dict, customer: str | None) -> None:
        """Revalidate a saved receipt against the source fence and active snapshot."""
        with self._lock:
            self._validate_corpus(retrieval["collection"])
            snapshot = self._require_snapshot()
            day = date.fromisoformat(retrieval["as_of"])

            def accessible(part):
                return (part.doc.acl in ("public", customer)
                        and part.doc.valid_from <= day <= (part.doc.valid_to or date.max))

            for row in (*retrieval["candidates"], *retrieval["matches"]):
                part = snapshot.chunks.get(row["chunk_id"])
                if (part is None or not accessible(part)
                        or any(row[key] != value for key, value in part.metadata().items())
                        or ("text" in row and row["text"] != part.text)):
                    raise ValueError("历史资料已变更或当前无权访问。请用 /new 重新查证。")
            for page in retrieval["section_pages"]:
                start, end, total = page["start_index"], page["end_index"], page["total_chunks"]
                section = snapshot.sections.get(page["parent_id"], ())
                if (not 0 <= start <= end < total or total != len(section) or not accessible(section[0])
                        or page != self._section_page(page["parent_id"], start, end)):
                    raise ValueError("条款游标的范围或正文已失效，请重新检索。")

    @staticmethod
    def incomplete_sections(pages: list[dict]) -> list[str]:
        """Check coverage of the cited help sections."""
        coverage, headings = {}, {}
        for page in pages:
            key = (page["document_id"], page["document_version"], page["document_hash"], page["parent_id"], page["total_chunks"])
            coverage.setdefault(key, set()).update(row["chunk_index"] for row in page["chunks"])
            headings[key] = page["title_path"][-1]
        return sorted({headings[key] for key, indices in coverage.items() if len(indices) < key[-1]})

    def passage(self, chunk_id: str) -> str:
        part = self.chunks[chunk_id]
        return f"{part.title}\n{part.text}"

    def _recall(self, query: str, vector: list[float], day: int,
                audiences: tuple[str, ...], topic: str | None) -> dict[str, dict]:
        snapshot = self._require_snapshot()
        config = snapshot.manifest.config
        terms = set(tokens(query))
        topic_filter = " AND topic = ?" if topic is not None else ""
        topic_args = (topic,) if topic is not None else ()
        rows = {}
        if terms:
            expression = " OR ".join(f'"{term}"' for term in sorted(terms))
            placeholders = ",".join("?" for _ in audiences)
            lexical = snapshot.db.execute(
                "SELECT id, bm25(help) AS score FROM help WHERE help MATCH ? "
                f"AND valid_from <= ? AND valid_to >= ? AND acl IN ({placeholders}){topic_filter} ORDER BY score, id LIMIT ?",
                (expression, day, day, *audiences, *topic_args, config.recall_k),
            )
            rows.update({key: {"lexical_rank": rank, "bm25": score} for rank, (key, score) in enumerate(lexical, 1)})
        embedding = sqlite_vec.serialize_float32(vector)
        dense = [row for audience in audiences for row in snapshot.db.execute(
            "SELECT rowid, distance FROM dense_help WHERE embedding MATCH ? AND k = ? "
            f"AND valid_from <= ? AND valid_to >= ? AND acl = ?{topic_filter} ORDER BY distance",
            (embedding, config.recall_k, day, day, audience, *topic_args),
        )]
        dense.sort(key=lambda row: (row[1], row[0]))
        for rank, (row_id, distance) in enumerate(dense[:config.recall_k], 1):
            rows.setdefault(snapshot.row_ids[row_id - 1], {}).update(vector_rank=rank, vector_distance=distance)
        for row in rows.values():
            row["fusion_score"] = sum(weight / (config.rrf_k + row[method]) for weight, method in
                                      ((config.lexical_weight, "lexical_rank"),
                                       (1 - config.lexical_weight, "vector_rank")) if method in row)
        keys = sorted(rows, key=lambda key: (-rows[key]["fusion_score"], key))[:config.recall_k]
        return {key: rows[key] for key in keys}

    def _section_page(self, parent_id: str, start: int, end: int) -> dict:
        parts = self._require_snapshot().sections[parent_id]
        return {**parts[0].section_metadata(), "start_index": start, "end_index": end, "total_chunks": len(parts),
                "chunks": [{**part.chunk_metadata(), "text": part.text} for part in parts[start:end + 1]]}

    def read_section(self, receipt: dict, parent_id: str, start: int, end: int, *, customer: str | None = None) -> dict:
        with self._lock:
            return self._read_section(receipt, parent_id, start, end, customer)

    def _read_section(self, receipt: dict, parent_id: str, start: int, end: int, customer: str | None) -> dict:
        page = next((row for row in receipt["section_pages"] if row["parent_id"] == parent_id), None)
        if page is None:
            raise ValueError("只能续读本轮回执中的同一文档小节。")
        if not 0 <= start <= end < page["total_chunks"] or end - start + 1 > MAX_SECTION_READ:
            raise ValueError(f"续读范围越界；每次只能读取相邻的 1 至 {MAX_SECTION_READ} 块。")
        if start != page["end_index"] + 1 and end != page["start_index"] - 1:
            raise ValueError("游标只能连续翻页，不能跳页或重叠。")
        self.validate_retrieval(receipt, customer)
        result = {**receipt, "candidates": [], "matches": [], "section_pages": [self._section_page(parent_id, start, end)]}
        self.validate_retrieval(result, customer)
        return result

    def search(self, collection: Collection, query: str, today: date, *, customer: str | None = None,
               topic: str | None = None) -> dict:
        return self.search_many(collection, [query], today, customer=customer, topic=topic)

    def search_many(self, collection: Collection, queries: list[str], today: date, *, customer: str | None = None,
                    topic: str | None = None) -> dict:
        """Return one receipt whose representatives use each parent's best child across the queries."""
        with self._lock:
            return self._search_many(collection, queries, today, customer, topic)

    def _search_many(self, collection: Collection, queries: list[str], today: date, customer: str | None,
                     topic: str | None) -> dict:
        if collection != "help":
            raise ValueError("RAG 仅检索帮助文档。")
        if not isinstance(queries, list) or not 1 <= len(queries) <= MAX_SEARCH_QUERIES:
            raise ValueError(f"请提供 1 至 {MAX_SEARCH_QUERIES} 条检索查询。")
        if any(not isinstance(query, str) or not 1 <= len(query.strip()) <= MAX_SEARCH_QUERY_LENGTH for query in queries):
            raise ValueError(f"每条检索查询必须非空且不超过 {MAX_SEARCH_QUERY_LENGTH} 字符。")
        queries = list(dict.fromkeys(query.strip() for query in queries))
        config = self.config
        self._validate_corpus(collection)
        day = today.toordinal()
        audiences = ("public", customer) if customer and customer != "public" else ("public",)
        scored = {}
        models = self._search_models()
        vectors = models.embed(queries, query=True)
        for query, vector in zip(queries, vectors, strict=True):
            rows = self._recall(query, vector, day, audiences, topic)
            scores = models.rerank(query, [self.passage(key) for key in rows])
            for (key, row), score in zip(rows.items(), scores, strict=True):
                previous = scored.get(key)
                if previous is None or (score, row["fusion_score"]) > (previous["rerank_score"], previous["fusion_score"]):
                    scored[key] = {**row, "rerank_score": score}

        def recall_order(key):
            return -scored[key]["fusion_score"], key

        ranked = sorted(scored, key=lambda key: (-scored[key]["rerank_score"], *recall_order(key)))
        best = ranked[0] if ranked and scored[ranked[0]]["rerank_score"] >= config.min_score else None

        # Keep the audit bounded by recall_k, but always retain the anchor if selected.
        candidate_keys = sorted(scored, key=lambda key: (key != best, *recall_order(key)))[:config.recall_k]
        candidates = {key: {**self.chunks[key].metadata(), "recall_rank": rank, "lexical_rank": None,
                            "bm25": None, "vector_rank": None, "vector_distance": None, **scored[key]}
                      for rank, key in enumerate(sorted(candidate_keys, key=recall_order), 1)}
        matches, pages = [], []
        if best is not None:
            part = self.chunks[best]
            matches.append({**candidates[best], "rank": 1, "text": part.text})
            start = end = part.chunk_index
            for key in ranked[1:]:
                if scored[key]["rerank_score"] < config.min_score:
                    break
                other = self.chunks[key]
                left, right = min(start, other.chunk_index), max(end, other.chunk_index)
                if other.parent_id == part.parent_id and right - left < INITIAL_WINDOW:
                    start, end = left, right
            if start == 1 and end < INITIAL_WINDOW:
                start = 0
            pages.append(self._section_page(part.parent_id, start, end))
        result = {"collection": collection, "as_of": str(today), "topic": topic,
                  "candidates": list(candidates.values()), "matches": matches, "section_pages": pages,
                  "config": {"recall_k": config.recall_k, "top_k": 1, "min_score": config.min_score,
                             "chunk": config.help.model_dump(), "lexical_weight": config.lexical_weight,
                             "rrf_k": config.rrf_k, "embedding_model": MODELS["embedding"][0],
                             "reranker_model": MODELS["reranker"][0]}}
        self.validate_retrieval(result, customer)
        return result


def evaluate(kb: SupportKnowledge) -> dict:
    cases = json.loads((PROJECT_ROOT / "tests" / "support_golden.json").read_text(encoding="utf-8"))
    recall, before, after, rejected = [], [], [], []
    for case in cases:
        result = kb.search(case["collection"], case["query"], date.fromisoformat(case["date"]))
        if case["doc"] is None:
            rejected.append(not result["matches"])
            continue
        def relevant(row):
            return row["document_id"] == case["doc"] and ("heading" not in case or row["title_path"][-1] == case["heading"])

        recall.append(any(relevant(row) for row in result["candidates"]))
        before.append(next((1 / row["recall_rank"] for row in result["candidates"]
                            if row["recall_rank"] <= result["config"]["top_k"] and relevant(row)), 0))
        after.append(next((1 / row["rank"] for row in result["matches"] if relevant(row)), 0))
    return {"answerable": len(recall), "no_hit": len(rejected), "recall_at_k": sum(recall) / len(recall),
            "hybrid_mrr_at_top_k": sum(before) / len(before), "reranked_mrr_at_top_k": sum(after) / len(after),
            "no_hit_rejected": sum(rejected)}
