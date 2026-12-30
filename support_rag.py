"""Local customer-support retrieval. No network, real tracking, or payout operations."""
import argparse
import csv
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from threading import Lock
from typing import Annotated, Literal
import unicodedata

import apsw
import sqlite_vec
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints

from rag_models import MODELS, NeuralSearch
from support_chunks import Offsets, Section, parse_sections, section_paths, semantic_chunks

ROOT = Path(__file__).resolve().parent / "data" / "support"
DEFAULT_TENANT = "logistics"
Collection = Literal["policy", "help"]
COLLECTIONS: tuple[Collection, ...] = ("policy", "help")
MAX_SEARCH_QUERIES = 3
MAX_SEARCH_QUERY_LENGTH = 240
INITIAL_WINDOW = 3
MAX_SECTION_READ = 3
DEFAULT_CHUNK_SIZE = 480
# Chinese runs are indexed as overlapping bigrams; Latin words and codes stay intact.
RUNS = re.compile(r"[\u3400-\u9fff]+|[a-z0-9]+")


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ChunkConfig(Config):
    # Leave room for special tokens in the 512-token embedding model.
    size: Annotated[int, Field(ge=30, le=500)]


class RAGConfig(Config):
    policy: ChunkConfig = ChunkConfig(size=DEFAULT_CHUNK_SIZE)
    help: ChunkConfig = ChunkConfig(size=DEFAULT_CHUNK_SIZE)
    recall_k: Annotated[int, Field(ge=1, le=60)] = 16
    min_score: Annotated[float, Field(ge=0, le=1)] = 0.45
    lexical_weight: Annotated[float, Field(gt=0, lt=1)] = 0.5
    rrf_k: Annotated[int, Field(ge=1, le=120)] = 30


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
    content_type: Literal["policy", "help", "api", "example", "incident"] | None = None
    source: str = ""
    mime_type: str = "application/json"
    document_hash: str = ""


ProofRef = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Waybill(Config):
    id: Annotated[str, Field(pattern=r"^WB-[0-9]{4}$")]
    owner: Annotated[str, Field(pattern=r"^customer-[a-z]+$")]
    status: str
    scanned_at: str
    declared_value: bool | None = None
    stage: Literal["pending_dispatch", "in_transit", "delivered", "lost", "returned", "unknown"] = "unknown"
    delivered_on: date | None = None
    recipient_confirmed: StrictBool | None = None
    incident: Literal["damage", "loss"] | None = None
    incident_on: date | None = None
    value_cents: Annotated[int, Field(gt=0)] | None = None
    value_proof: ProofRef | None = None
    damage_proof: ProofRef | None = None
    opening_video: ProofRef | None = None
    delivery_proof: ProofRef | None = None
    loss_proof: ProofRef | None = None
    sender_approval: ProofRef | None = None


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


def read_publication(content: bytes) -> dict[str, dict[str, dict]]:
    """Read publication metadata; this table has no document text or retrieval instructions."""
    reader = csv.reader(StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
    if next(reader, None) != PUBLICATION_COLUMNS:
        raise ValueError("publication.csv 的发布元数据列不正确。")
    result = {collection: {} for collection in COLLECTIONS}
    for row in reader:
        if not row:
            continue
        if len(row) != len(PUBLICATION_COLUMNS):
            raise ValueError(f"publication.csv:{reader.line_num} 发布元数据字段不齐。")
        collection, heading, key, topic, version, start, end, tenant, acl = (field.strip() for field in row)
        if (collection not in result or not all((heading, key, topic, version, start, tenant, acl))
                or heading in result[collection]):
            raise ValueError(f"publication.csv:{reader.line_num} 发布元数据无效或文章标题重复。")
        result[collection][heading] = dict(id=key, topic=topic, version=version, valid_from=start,
                                          valid_to=end or None, tenant_id=tenant, acl=acl)
    return result


def load_corpus(collection: Collection, content: bytes, published: dict[str, dict]) -> list[Document]:
    mime, sections = parse_sections(content.decode("utf-8-sig"), ".md")
    articles, paths = {}, {}
    for section in sections:
        path = section.node_path
        if len(path) < 2:
            continue  # File heading and preamble are not help/policy articles.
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
                             source=f"data/support/{collection}.md#{fields['id']}", document_hash=digest, **fields))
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
        limit = config.size // 3
        indexed_title = heading[:heading_tokens[limit - 1][1]] if len(heading_tokens) > limit else heading
        body_size = config.size - len(offsets(indexed_title))
        for index, text in enumerate(semantic_chunks(section.body, body_size, offsets)):
            checksum = sha256(text.encode()).hexdigest()
            yield Chunk(f"{parent_id}:{index}:{checksum}", doc, parent_id, index, path, text, checksum, indexed_title)


class SupportKnowledge:
    def __init__(self, config_path: Path | None = None, root: Path = ROOT, *, models: NeuralSearch | None = None,
                 tenant_id: str = DEFAULT_TENANT):
        self.tenant_id, self.root = tenant_id, root
        self.config = (RAGConfig.model_validate_json(config_path.read_text(encoding="utf-8"))
                       if config_path else RAGConfig())
        publication = (root / "publication.csv").read_bytes()
        self._publication_hash = sha256(publication).digest()
        published = read_publication(publication)
        self._corpus_hashes = {}
        docs = []
        for collection in COLLECTIONS:
            content = (root / f"{collection}.md").read_bytes()
            self._corpus_hashes[collection] = sha256(content).digest()
            docs.extend(doc for doc in load_corpus(collection, content, published[collection]) if doc.tenant_id == self.tenant_id)
        if not docs:
            raise ValueError("当前租户的客服 Markdown 没有可索引的文章。")
        self._documents = {doc.id: doc for doc in docs}
        if len(self._documents) != len(docs):
            raise ValueError("客服文档 ID 重复。")
        self._parent_docs = {parent_id: doc.id for doc in docs for parent_id, _ in _parent_sections(doc)}
        self._sections: dict[str, list[Chunk]] = {}
        previous = {}
        for doc in sorted(docs, key=lambda item: item.valid_from):
            if doc.valid_to is not None and doc.valid_to < doc.valid_from:
                raise ValueError(f"{doc.id} 的生效区间无效。")
            if doc.collection == "policy":
                prior = previous.get(doc.topic)
                if prior is not None and (prior.valid_to is None or prior.valid_to >= doc.valid_from):
                    raise ValueError(f"{doc.topic} 有重叠的生效版本。")
                previous[doc.topic] = doc
        self.waybills = self.read_waybills()
        self.documents = docs
        self.chunks: dict[str, Chunk] = {}
        self._lock = Lock()
        self._models = models
        self._row_ids: list[str] = []
        self.db = apsw.Connection(":memory:")

    def read_waybills(self) -> dict[str, Waybill]:
        rows = json.loads((self.root / "waybills.json").read_text(encoding="utf-8"))
        waybills = [Waybill.model_validate(row) for row in rows]
        by_id = {item.id: item for item in waybills}
        if len(by_id) != len(waybills):
            raise ValueError("运单号重复。")
        return by_id

    def _validate_corpus(self, collection: Collection) -> None:
        try:
            publication = (self.root / "publication.csv").read_bytes()
        except OSError:
            publication = b""
        if sha256(publication).digest() != self._publication_hash:
            raise ValueError("知识发布元数据已变更或不可用，请重载知识库后重新查证。")
        try:
            content = (self.root / f"{collection}.md").read_bytes()
            unchanged = sha256(content).digest() == self._corpus_hashes[collection]
        except OSError:
            unchanged = False
        if not unchanged:
            raise ValueError("知识正文已变更或不可用，请重载知识库后重新查证。")

    def validate_retrieval(self, retrieval: dict, customer: str | None) -> None:
        """Revalidate a saved receipt before it is reused or shown."""
        self._validate_corpus(retrieval["collection"])
        day = date.fromisoformat(retrieval["as_of"])
        for row in (*retrieval["candidates"], *retrieval["matches"], *retrieval["section_pages"]):
            doc = self._documents.get(row["document_id"])
            if (doc is None or doc.acl not in ("public", customer) or doc.collection != retrieval["collection"]
                    or not doc.valid_from <= day <= (doc.valid_to or date.max)
                    or (doc.acl, doc.tenant_id, doc.version, doc.document_hash, doc.source, doc.topic)
                    != (row["acl"], row["tenant_id"], row["document_version"], row["document_hash"], row["source_uri"], row["topic"])
                    or (doc.valid_from, doc.valid_to) != (date.fromisoformat(row["effective_at"]),
                                                         date.fromisoformat(row["expires_at"]) if row["expires_at"] else None)
                    or self._parent_docs.get(row["parent_id"]) != doc.id):
                raise ValueError("历史资料已变更或当前无权访问。请用 /new 重新查证。")
        if retrieval["section_pages"]:
            with self._lock:
                self._prepare_chunks()
        for page in retrieval["section_pages"]:
            start, end, total = page["start_index"], page["end_index"], page["total_chunks"]
            section = self._sections.get(page["parent_id"], ())
            if (not 0 <= start <= end < total or total != len(section)
                    or page != self._section_page(page["parent_id"], start, end)):
                raise ValueError("条款游标的范围或正文已失效，请重新检索。")

    @staticmethod
    def incomplete_sections(pages: list[dict]) -> list[str]:
        """Check coverage of the cited sections, without inferring what policy should apply."""
        coverage, headings = {}, {}
        for page in pages:
            key = (page["document_id"], page["document_version"], page["document_hash"], page["parent_id"], page["total_chunks"])
            coverage.setdefault(key, set()).update(row["chunk_index"] for row in page["chunks"])
            headings[key] = page["title_path"][-1]
        return sorted({headings[key] for key, indices in coverage.items() if len(indices) < key[-1]})

    def passage(self, chunk_id: str) -> str:
        part = self.chunks[chunk_id]
        return f"{part.title}\n{part.text}"

    def _prepare_chunks(self):
        if self.chunks:
            return
        if self._models is None:
            self._models = NeuralSearch()
        indexed, sections = {}, {}
        for doc in self.documents:
            for part in chunks(doc, getattr(self.config, doc.collection), self._models.offsets):
                if part.id in indexed:
                    raise ValueError("客服资料包含重复的切片 ID。")
                indexed[part.id] = part
                sections.setdefault(part.parent_id, []).append(part)
        self.chunks, self._sections = indexed, sections

    def _index_vectors(self):
        if self._row_ids:
            return
        self._prepare_chunks()
        ids = list(self.chunks)
        vectors = self._models.embed([self.passage(key) for key in ids])
        if len(vectors) != len(ids) or not vectors:
            raise RuntimeError("客服语料没有生成完整的向量索引。")
        self.db.enableloadextension(True)
        try:
            self.db.loadextension(sqlite_vec.loadable_path())
        finally:
            self.db.enableloadextension(False)
        with self.db:
            for collection in ("policy", "help"):
                self.db.execute(f"CREATE VIRTUAL TABLE {collection} USING fts5(id UNINDEXED, valid_from UNINDEXED, "
                                "valid_to UNINDEXED, acl UNINDEXED, topic UNINDEXED, title, body)")
                self.db.executemany(f"INSERT INTO {collection} VALUES (?, ?, ?, ?, ?, ?, ?)", (
                    (chunk.id, chunk.doc.valid_from.toordinal(), (chunk.doc.valid_to or date.max).toordinal(),
                     chunk.doc.acl, chunk.doc.topic,
                     " ".join(tokens(" ".join((*chunk.heading_path, *chunk.doc.aliases)))), " ".join(tokens(chunk.text)))
                    for chunk in self.chunks.values() if chunk.doc.collection == collection
                ))
                self.db.execute(f"CREATE VIRTUAL TABLE dense_{collection} USING vec0(embedding float[{len(vectors[0])}] "
                                "distance_metric=cosine, valid_from integer, valid_to integer, acl text, topic text)")
                self.db.executemany(f"INSERT INTO dense_{collection}(rowid, embedding, valid_from, valid_to, acl, topic) "
                                    "VALUES (?, ?, ?, ?, ?, ?)", (
                    (row_id, sqlite_vec.serialize_float32(vector), doc.valid_from.toordinal(),
                     (doc.valid_to or date.max).toordinal(), doc.acl, doc.topic)
                    for row_id, (key, vector) in enumerate(zip(ids, vectors), 1)
                    if (doc := self.chunks[key].doc).collection == collection
                ))
        self._row_ids = ids

    def _recall(self, collection: Collection, query: str, vector: list[float], day: int,
                audiences: tuple[str, ...], topic: str | None) -> dict[str, dict]:
        config = self.config
        terms = set(tokens(query))
        topic_filter = " AND topic = ?" if topic is not None else ""
        topic_args = (topic,) if topic is not None else ()
        rows = {}
        if terms:
            expression = " OR ".join(f'"{term}"' for term in sorted(terms))
            placeholders = ",".join("?" for _ in audiences)
            lexical = self.db.execute(
                f"SELECT id, bm25({collection}) AS score FROM {collection} WHERE {collection} MATCH ? "
                f"AND valid_from <= ? AND valid_to >= ? AND acl IN ({placeholders}){topic_filter} ORDER BY score, id LIMIT ?",
                (expression, day, day, *audiences, *topic_args, config.recall_k),
            )
            rows.update({key: {"lexical_rank": rank, "bm25": score} for rank, (key, score) in enumerate(lexical, 1)})
        embedding = sqlite_vec.serialize_float32(vector)
        dense = [row for audience in audiences for row in self.db.execute(
            f"SELECT rowid, distance FROM dense_{collection} WHERE embedding MATCH ? AND k = ? "
            f"AND valid_from <= ? AND valid_to >= ? AND acl = ?{topic_filter} ORDER BY distance",
            (embedding, config.recall_k, day, day, audience, *topic_args),
        )]
        dense.sort(key=lambda row: (row[1], row[0]))
        for rank, (row_id, distance) in enumerate(dense[:config.recall_k], 1):
            rows.setdefault(self._row_ids[row_id - 1], {}).update(vector_rank=rank, vector_distance=distance)
        for row in rows.values():
            row["fusion_score"] = sum(weight / (config.rrf_k + row[method]) for weight, method in
                                      ((config.lexical_weight, "lexical_rank"),
                                       (1 - config.lexical_weight, "vector_rank")) if method in row)
        keys = sorted(rows, key=lambda key: (-rows[key]["fusion_score"], key))[:config.recall_k]
        return {key: rows[key] for key in keys}

    def _section_page(self, parent_id: str, start: int, end: int) -> dict:
        parts = self._sections[parent_id]
        return {**parts[0].section_metadata(), "start_index": start, "end_index": end, "total_chunks": len(parts),
                "chunks": [{**part.chunk_metadata(), "text": part.text} for part in parts[start:end + 1]]}

    def read_section(self, receipt: dict, parent_id: str, start: int, end: int, *, customer: str | None = None) -> dict:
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
        if collection not in ("policy", "help"):
            raise ValueError("未知客服资料集合。")
        if not isinstance(queries, list) or not 1 <= len(queries) <= MAX_SEARCH_QUERIES:
            raise ValueError(f"请提供 1 至 {MAX_SEARCH_QUERIES} 条检索查询。")
        if any(not isinstance(query, str) or not 1 <= len(query.strip()) <= MAX_SEARCH_QUERY_LENGTH for query in queries):
            raise ValueError(f"每条检索查询必须非空且不超过 {MAX_SEARCH_QUERY_LENGTH} 字符。")
        queries = list(dict.fromkeys(query.strip() for query in queries))
        config = self.config
        day = today.toordinal()
        audiences = ("public", customer) if customer and customer != "public" else ("public",)
        scored = {}
        with self._lock:
            self._index_vectors()
            vectors = self._models.embed(queries, query=True)
            for query, vector in zip(queries, vectors, strict=True):
                rows = self._recall(collection, query, vector, day, audiences, topic)
                scores = self._models.rerank(query, [self.passage(key) for key in rows])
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
                             "chunk": getattr(config, collection).model_dump(), "lexical_weight": config.lexical_weight,
                             "rrf_k": config.rrf_k, "embedding_model": MODELS["embedding"][0],
                             "reranker_model": MODELS["reranker"][0]}}
        self.validate_retrieval(result, customer)
        return result


def evaluate(kb: SupportKnowledge) -> dict:
    cases = json.loads((ROOT / "golden.json").read_text(encoding="utf-8"))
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="本地客服 RAG 检索与评测")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--collection", choices=("policy", "help"), default="help")
    parser.add_argument("--date", type=date.fromisoformat, default=date.today())
    parser.add_argument("query", nargs="?", help="不传查询时运行标注集评测")
    args = parser.parse_args()
    kb = SupportKnowledge(args.config)
    try:
        print(json.dumps(kb.search(args.collection, args.query, args.date) if args.query else evaluate(kb),
                         ensure_ascii=False, indent=2))
    finally:
        kb.db.close()
