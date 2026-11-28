"""Turn text into embeddings: lists of numbers where similar meanings sit close together.

The model runs inside the service on the CPU, so no request ever leaves the server.
It embeds roughly a thousand product titles a second while indexing and one query in
under a millisecond.

To run a model that is not an ONNX export (a PyTorch checkpoint, a hosted API), write a
class with the two ``Encoder`` methods and add it to ``ENCODERS`` under a new kind.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from fashion_search.model_registry import ModelSpec


class Encoder(Protocol):
    def encode_documents(self, texts: Sequence[str], progress: Callable[[int], None] | None = None) -> np.ndarray:
        """One unit-length float32 row per product text, reporting rows done to ``progress``."""
        ...

    def encode_query(self, text: str) -> np.ndarray:
        """One unit-length float32 vector for a shopper's query."""
        ...


class OnnxEncoder:
    """Any BERT-style model exported to ONNX with a ``tokenizer.json`` beside it."""

    def __init__(
        self,
        model_dir: Path,
        *,
        pooling: str = "mean",
        max_tokens: int = 128,
        query_prefix: str = "",
        document_prefix: str = "",
        batch_size: int = 256,
    ) -> None:
        self._tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=max_tokens)
        self._tokenizer.enable_padding(pad_id=self._pad_id(), pad_token=self._pad_token())
        options = ort.SessionOptions()
        options.log_severity_level = 3
        self._session = ort.InferenceSession(str(model_dir / "model.onnx"), options, providers=["CPUExecutionProvider"])
        self._input_names = {i.name for i in self._session.get_inputs()}
        self._pooling = pooling
        self._query_prefix = query_prefix
        self._document_prefix = document_prefix
        self._batch_size = batch_size

    def _pad_token(self) -> str:
        """BERT-style models pad with [PAD], RoBERTa and MPNet with <pad>."""
        return next((t for t in ("[PAD]", "<pad>") if self._tokenizer.token_to_id(t) is not None), "[PAD]")

    def _pad_id(self) -> int:
        return self._tokenizer.token_to_id(self._pad_token()) or 0

    @classmethod
    def from_spec(cls, spec: ModelSpec, model_dir: Path) -> OnnxEncoder:
        return cls(
            model_dir,
            pooling=spec.pooling,
            max_tokens=spec.max_tokens,
            query_prefix=spec.query_prefix,
            document_prefix=spec.document_prefix,
        )

    def encode_documents(self, texts: Sequence[str], progress: Callable[[int], None] | None = None) -> np.ndarray:
        batches = []
        for start in range(0, len(texts), self._batch_size):
            batch = [self._document_prefix + t for t in texts[start : start + self._batch_size]]
            batches.append(self._embed(batch))
            if progress:
                progress(min(start + self._batch_size, len(texts)))
        return np.vstack(batches) if batches else np.zeros((0, 0), dtype=np.float32)

    def encode_query(self, text: str) -> np.ndarray:
        vector: np.ndarray = self._embed([self._query_prefix + text])[0]
        return vector

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        encodings = self._tokenizer.encode_batch(list(texts))
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.zeros_like(ids)
        token_vectors = self._session.run(None, feeds)[0]
        if self._pooling == "cls":
            return normalise_rows(token_vectors[:, 0])
        weights = mask[..., None].astype(np.float32)
        return normalise_rows((token_vectors * weights).sum(axis=1) / np.clip(weights.sum(axis=1), 1e-9, None))


# How each kind of model is turned into an Encoder. A new kind is one class and one line.
ENCODERS: dict[str, Callable[[ModelSpec, Path], Encoder]] = {
    "onnx": OnnxEncoder.from_spec,
}


def load_encoder(spec: ModelSpec, home: Path) -> Encoder:
    if spec.kind not in ENCODERS:
        raise ValueError(f"Model {spec.name!r} has kind {spec.kind!r}; known kinds: {', '.join(ENCODERS)}")
    return ENCODERS[spec.kind](spec, spec.directory(home))


def normalise_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    normalised: np.ndarray = (matrix / np.clip(norms, 1e-12, None)).astype(np.float32)
    return normalised
