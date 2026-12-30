"""Local customer-support retrieval. No network, real tracking, or payout operations."""
import argparse
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re
from threading import Lock
from typing import Annotated, Literal
import unicodedata

import apsw
import sqlite_vec
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from rag_models import MODELS, NeuralSearch
from support_chunks import Offsets, Section, parse_sections, section_paths, token_chunks

ROOT = Path(__file__).resolve().parent / "data" / "support"
DEFAULT_TENANT = "logistics"
Collection = Literal["policy", "help"]
DATA_NOTICE = "当前客服使用合成样例数据，不代表官方政策或实际运单。"
MAX_SEARCH_QUERIES = 3
MAX_SEARCH_QUERY_LENGTH = 240
MAX_MATCHED_PARENTS = 2
PARENT_CONTEXT_TOKEN_BUDGET = 4096
# Chinese runs are indexed as overlapping bigrams; Latin words and codes stay intact.
RUNS = re.compile(r"[\u3400-\u9fff]+|[a-z0-9]+")


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ChunkConfig(Config):
    size: Annotated[int, Field(ge=30, le=440)]
    overlap: Annotated[int, Field(ge=0, le=200)] = 0

    @model_validator(mode="after")
    def check_overlap(self):
        if self.overlap >= self.size:
            raise ValueError("切片 overlap 必须小于 size。")
        return self


class RAGConfig(Config):
    policy: ChunkConfig = ChunkConfig(size=300)
    help: ChunkConfig = ChunkConfig(size=100, overlap=16)
    recall_k: Annotated[int, Field(ge=1, le=60)] = 16
    top_k: Annotated[int, Field(ge=1, le=8)] = 3
    min_score: Annotated[float, Field(ge=0, le=1)] = 0.45
    lexical_weight: Annotated[float, Field(gt=0, lt=1)] = 0.5
    rrf_k: Annotated[int, Field(ge=1, le=120)] = 30

    @model_validator(mode="after")
    def check_rank(self):
        if self.top_k > self.recall_k:
            raise ValueError("top_k 不得超过 recall_k。")
        return self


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
    file: str | None = None
    acl: Annotated[str, Field(pattern=r"^(public|customer-[a-z]+)$")] = "public"
    tenant_id: Annotated[str, Field(pattern=r"^[a-z0-9-]+$")] = DEFAULT_TENANT
    language: Annotated[str, Field(min_length=1)] = "zh-CN"
    content_type: Literal["policy", "help", "api", "example", "incident"] | None = None
    source: str = ""
    mime_type: str = "application/json"
    document_hash: str = ""

    @model_validator(mode="after")
    def one_source(self):
        if bool(self.sections) == bool(self.file):
            raise ValueError("文档必须提供 sections 或 file，且只能选择一种来源。")
        return self


ProofRef = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Waybill(Config):
    id: Annotated[str, Field(pattern=r"^WB-[0-9]{4}$")]
    owner: Annotated[str, Field(pattern=r"^customer-[a-z]+$")]
    status: str
    scanned_at: str
    declared_value: bool | None = None
    stage: Literal["pending_dispatch", "in_transit", "delivered", "lost", "returned", "unknown"] = "unknown"
    delivered_on: date | None = None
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
    heading_path: tuple[str, ...]
    text: str
    checksum: str
    title: str

    def metadata(self) -> dict:
        doc = self.doc
        return {"chunk_id": self.id, "document_id": doc.id, "document_version": doc.version,
                "parent_id": self.parent_id, "title_path": list(self.heading_path), "source_uri": doc.source,
                "effective_at": str(doc.valid_from), "expires_at": str(doc.valid_to) if doc.valid_to else None,
                "tenant_id": doc.tenant_id, "acl": doc.acl, "language": doc.language,
                "content_type": doc.content_type or doc.collection, "mime_type": doc.mime_type,
                "document_hash": doc.document_hash, "checksum": self.checksum, "topic": doc.topic}


def normalized(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def tokens(text: str) -> list[str]:
    return [term for run in RUNS.findall(normalized(text))
            for term in ([run[i:i+2] for i in range(len(run) - 1)] if len(run) > 1 and ord(run[0]) > 127 else [run])]


def load_document(row: dict, root: Path) -> Document:
    doc = Document.model_validate(row)
    if not doc.file:
        original = json.dumps(row, ensure_ascii=False, sort_keys=True).encode()
        return doc.model_copy(update={"source": f"data/support/documents.json#{doc.id}",
                                      "document_hash": sha256(original).hexdigest()})
    path = (root / doc.file).resolve()
    relative = path.relative_to(root.resolve())
    original = path.read_bytes()
    mime_type, sections = parse_sections(original.decode("utf-8-sig"), relative.suffix.lower())
    if not sections:
        raise ValueError(f"客服资料 {relative} 没有可索引的结构单元。")
    return doc.model_copy(update={"sections": sections, "source": f"data/support/{relative.as_posix()}",
                                  "mime_type": mime_type, "document_hash": sha256(original).hexdigest()})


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
        limit = min(config.size // 3, config.size - config.overlap - 1)
        indexed_title = heading[:heading_tokens[limit - 1][1]] if 0 < limit < len(heading_tokens) else heading if limit else ""
        body_size = config.size - len(offsets(indexed_title))
        seen = set()
        for text in token_chunks(section.body.strip(), body_size, config.overlap, offsets):
            checksum = sha256(text.encode()).hexdigest()
            if checksum not in seen:
                seen.add(checksum)
                yield Chunk(f"{parent_id}:{checksum}", doc, parent_id, path, text, checksum, indexed_title)


class SupportKnowledge:
    def __init__(self, config_path: Path | None = None, root: Path = ROOT, *, models: NeuralSearch | None = None,
                 tenant_id: str = DEFAULT_TENANT):
        self.tenant_id, self.root = tenant_id, root
        self.config = (RAGConfig.model_validate_json(config_path.read_text(encoding="utf-8"))
                       if config_path else RAGConfig())
        self._manifest_path = root / "documents.json"
        manifest = self._manifest_path.read_bytes()
        self._manifest_hash = sha256(manifest).digest()
        docs = [load_document(row, root) for row in json.loads(manifest)
                if row.get("tenant_id", DEFAULT_TENANT) == self.tenant_id]
        self._documents = {doc.id: doc for doc in docs}
        if len(self._documents) != len(docs):
            raise ValueError("客服文档 ID 重复。")
        self._parents = {parent_id: section.body.strip()
                         for doc in docs for parent_id, section in _parent_sections(doc)}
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

    def validate_policy_references(self, topics: set[str], sections: dict[str, list[str]], checks: set[str]) -> None:
        policies = {doc.id: doc for doc in self.documents if doc.collection == "policy" and doc.topic in topics
                    and doc.content_type in (None, "policy")}
        if topics != {doc.topic for doc in policies.values()}:
            raise ValueError("业务规则引用了未登记的政策主题。")
        if sections.keys() != policies.keys() or checks - policies.keys():
            raise ValueError("条款或凭证配置引用了未登记的政策版本，或缺少适用版本。")
        for doc_id, headings in sections.items():
            available = [section.heading for section in policies[doc_id].sections]
            if any(available.count(heading) != 1 for heading in headings):
                raise ValueError(f"引用了不存在或不唯一的必需条款：{doc_id}。")

    def _validate_manifest(self) -> None:
        try:
            unchanged = sha256(self._manifest_path.read_bytes()).digest() == self._manifest_hash
        except OSError:
            unchanged = False
        if not unchanged:
            raise ValueError("知识目录已变更或不可用，请重载知识库后重新查证。")

    def validate_retrieval(self, retrieval: dict, customer: str | None) -> None:
        """Revalidate a saved receipt before it is reused or shown."""
        self._validate_manifest()
        day = date.fromisoformat(retrieval["as_of"])
        checked_files = set()
        for row in (*retrieval["candidates"], *retrieval["matches"]):
            doc = self._documents.get(row["document_id"])
            if (doc is None or doc.acl not in ("public", customer) or doc.collection != retrieval["collection"]
                    or not doc.valid_from <= day <= (doc.valid_to or date.max)
                    or (doc.acl, doc.tenant_id, doc.version, doc.document_hash, doc.source, doc.topic)
                    != (row["acl"], row["tenant_id"], row["document_version"], row["document_hash"], row["source_uri"], row["topic"])
                    or (doc.valid_from, doc.valid_to) != (date.fromisoformat(row["effective_at"]),
                                                         date.fromisoformat(row["expires_at"]) if row["expires_at"] else None)
                    or row["parent_id"] not in self._parents):
                raise ValueError("历史资料已变更或当前无权访问。请用 /new 重新查证。")
            if doc.file and doc.id not in checked_files:
                root = self._manifest_path.parent.resolve()
                path = (root / doc.file).resolve()
                try:
                    path.relative_to(root)
                    unchanged = sha256(path.read_bytes()).hexdigest() == doc.document_hash
                except (OSError, ValueError):
                    unchanged = False
                if not unchanged:
                    raise ValueError("知识正文已变更或不可用，请重载知识库后重新查证。")
                checked_files.add(doc.id)
        parents = {row["parent_id"] for row in retrieval["matches"]}
        if any(row["parent_id"] not in parents or self._parents.get(row["parent_id"]) != row["text"]
               for row in retrieval.get("parent_contexts", ())):
            raise ValueError("历史条款上下文已变更。请用 /new 重新查证。")

    def missing_policy_sections(self, retrieval: dict, required: dict[str, tuple[str, ...]]) -> list[str]:
        matches = retrieval["matches"]
        expanded = {row["parent_id"] for row in retrieval["parent_contexts"]}
        present = {(row["document_id"], row["title_path"][-1]) for row in matches
                   if row["parent_id"] in expanded or row["text"] == self._parents.get(row["parent_id"])}
        documents = {row["document_id"] for row in matches}
        if not documents or documents - required.keys():
            return ["适用政策正文"]
        expected = {(doc_id, heading) for doc_id in documents for heading in required[doc_id]}
        return sorted(heading for _, heading in expected - present)

    def passage(self, chunk_id: str) -> str:
        part = self.chunks[chunk_id]
        return f"{part.title}\n{part.text}"

    def _index_vectors(self):
        if self._row_ids:
            return
        if self._models is None:
            self._models = NeuralSearch()
        parts = [part for doc in self.documents
                 for part in chunks(doc, getattr(self.config, doc.collection), self._models.offsets)]
        self.chunks = {part.id: part for part in parts}
        if len(self.chunks) != len(parts):
            raise ValueError("客服资料包含重复的切片 ID。")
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
        top_k = min(config.top_k, MAX_MATCHED_PARENTS)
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

        # Select each parent's highest-scoring child before applying the parent limit.
        selected = {}
        for key in sorted(scored, key=lambda key: (-scored[key]["rerank_score"], *recall_order(key))):
            if scored[key]["rerank_score"] < config.min_score:
                break
            selected.setdefault(self.chunks[key].parent_id, key)
            if len(selected) == top_k:
                break

        # Keep the audit bounded by recall_k, but always retain the returned representatives.
        match_keys = set(selected.values())
        candidate_keys = sorted(scored, key=lambda key: (key not in match_keys, *recall_order(key)))[:config.recall_k]
        candidates = {key: {**self.chunks[key].metadata(), "recall_rank": rank, "lexical_rank": None,
                            "bm25": None, "vector_rank": None, "vector_distance": None, **scored[key]}
                      for rank, key in enumerate(sorted(candidate_keys, key=recall_order), 1)}
        matches = [{**candidates[key], "rank": rank, "text": self.chunks[key].text}
                   for rank, key in enumerate(selected.values(), 1)]
        parents = []
        remaining = PARENT_CONTEXT_TOKEN_BUDGET
        for parent_id, key in selected.items():
            body = self._parents[parent_id]
            if body != self.chunks[key].text:
                size = len(self._models.offsets(body))
                if size <= remaining:
                    parents.append({"parent_id": parent_id, "text": body})
                    remaining -= size
        result = {"collection": collection, "as_of": str(today), "topic": topic,
                  "candidates": list(candidates.values()), "matches": matches, "parent_contexts": parents,
                  "config": {"recall_k": config.recall_k, "top_k": top_k, "min_score": config.min_score,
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
    parser = argparse.ArgumentParser(description="本地合成客服 RAG 检索与评测")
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
