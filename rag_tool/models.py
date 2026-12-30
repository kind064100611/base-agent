"""Pinned public BGE models, executed locally with ONNX Runtime (no remote inference)."""
from pathlib import Path
import subprocess

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .chunks import token_chunks


MODEL_TOKEN_LIMIT = 512
MODEL_ROOT = Path(__file__).resolve().parents[1] / ".business-state" / "rag-models"
MODELS = {
    "embedding": ("Xenova/bge-small-zh-v1.5", "75c43b069aac4d136ba6bc1122f995fedcfd2781"),
    "reranker": ("Xenova/bge-reranker-base", "280bcc27a84e0b898c251e06fddb25171bd9b101"),
}
FILES = ("tokenizer.json", "onnx/model_quantized.onnx")


class RAGSetupError(RuntimeError):
    """A prerequisite for local neural retrieval is missing."""


def download_models(root: Path = MODEL_ROOT) -> None:
    for kind, (repo, revision) in MODELS.items():
        folder = root / kind
        folder.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            target = folder / Path(name).name
            if target.is_file() and target.stat().st_size:
                continue
            partial = target.with_suffix(target.suffix + ".part")
            subprocess.run(["curl", "-fsSL", "--retry", "1", "--max-time", "180", "-o", str(partial),
                            f"https://huggingface.co/{repo}/resolve/{revision}/{name}?download=true"], check=True)
            partial.replace(target)


class NeuralSearch:
    def __init__(self, root: Path = MODEL_ROOT):
        self.models = {}
        self.chunk_tokenizer = None
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        for kind in MODELS:
            directory = root / kind
            paths = tuple(directory / Path(name).name for name in FILES)
            if not all(path.is_file() for path in paths):
                raise RAGSetupError("客服 RAG 缺少本地向量或重排模型；请先运行 python -m rag_tool.models。")
            tokenizer = Tokenizer.from_file(str(paths[0]))
            if kind == "embedding":
                self.chunk_tokenizer = Tokenizer.from_str(tokenizer.to_str())
                self.chunk_tokenizer.no_padding()
                self.chunk_tokenizer.no_truncation()
            pad_token = "[PAD]" if tokenizer.token_to_id("[PAD]") is not None else "<pad>"
            tokenizer.enable_padding(pad_id=tokenizer.token_to_id(pad_token), pad_token=pad_token)
            if kind == "embedding":
                tokenizer.enable_truncation(max_length=MODEL_TOKEN_LIMIT)
            else:
                tokenizer.no_truncation()
            session = ort.InferenceSession(str(paths[1]), sess_options=options, providers=["CPUExecutionProvider"])
            self.models[kind] = tokenizer, session

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return self.chunk_tokenizer.encode(text, add_special_tokens=False).offsets

    def _run(self, kind, texts):
        tokenizer, session = self.models[kind]
        encoded = tokenizer.encode_batch(texts)
        if any(len(row.ids) > MODEL_TOKEN_LIMIT for row in encoded):
            raise ValueError("检索查询或片段超出模型输入长度。")
        columns = {"input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"}
        inputs = {item.name: np.array([getattr(row, columns[item.name]) for row in encoded], dtype=np.int64)
                  for item in session.get_inputs()}
        return session.run(None, inputs)[0]

    def embed(self, texts: list[str], *, query: bool = False) -> list[list[float]]:
        if query:
            texts = ["为这个句子生成表示以用于检索相关文章：" + text for text in texts]
        result = []
        for start in range(0, len(texts), 12):
            vectors = self._run("embedding", texts[start:start + 12])[:, 0, :]
            normalized = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
            result.extend(normalized.tolist())
        return result

    def _rerank_windows(self, query: str, passages: list[str]):
        tokenizer = self.models["reranker"][0]
        budget = MODEL_TOKEN_LIMIT - len(tokenizer.encode(query, "").ids)
        if budget < 32:
            raise ValueError("检索查询过长，请缩短后重试。")
        for index, passage in enumerate(passages):
            if len(tokenizer.encode(query, passage).ids) <= MODEL_TOKEN_LIMIT:
                yield index, (query, passage)
                continue
            spans = lambda text: tokenizer.encode(text, add_special_tokens=False).offsets
            for window in token_chunks(passage, budget, 16, spans):
                yield index, (query, window)

    def rerank(self, query: str, passages: list[str]) -> list[float]:
        scores = [0.0] * len(passages)
        windows = list(self._rerank_windows(query, passages)) if passages else []
        for start in range(0, len(windows), 8):
            indices, pairs = zip(*windows[start:start + 8])
            logits = self._run("reranker", list(pairs)).reshape(-1)
            for index, score in zip(indices, 1 / (1 + np.exp(-np.clip(logits, -60, 60))), strict=True):
                scores[index] = max(scores[index], float(score))
        return scores


if __name__ == "__main__":
    download_models()
    print("已下载固定版本的中文向量模型和交叉编码重排模型。")
