"""Turn text into embeddings: lists of numbers where similar meanings sit close together.

The model runs inside the service on the CPU, so no request ever leaves the server.
It embeds roughly a thousand product titles a second while indexing and one query in
under a millisecond.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


class Encoder(Protocol):
    def encode(self, texts: Sequence[str], progress: Callable[[int], None] | None = None) -> np.ndarray:
        """Return one L2-normalised float32 row per text, reporting rows done to ``progress``."""
        ...


class OnnxEncoder:
    """Mean-pooled embeddings from a BERT-style ONNX export such as all-MiniLM-L6-v2."""

    def __init__(self, model_dir: Path, *, max_tokens: int = 128, batch_size: int = 256) -> None:
        self._tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=max_tokens)
        self._tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.log_severity_level = 3
        self._session = ort.InferenceSession(str(model_dir / "model.onnx"), options, providers=["CPUExecutionProvider"])
        self._input_names = {i.name for i in self._session.get_inputs()}
        self._batch_size = batch_size

    def encode(self, texts: Sequence[str], progress: Callable[[int], None] | None = None) -> np.ndarray:
        batches = []
        for start in range(0, len(texts), self._batch_size):
            batches.append(self._encode_batch(texts[start : start + self._batch_size]))
            if progress:
                progress(min(start + self._batch_size, len(texts)))
        if not batches:
            return np.zeros((0, 0), dtype=np.float32)
        return np.vstack(batches)

    def _encode_batch(self, texts: Sequence[str]) -> np.ndarray:
        encodings = self._tokenizer.encode_batch(list(texts))
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.zeros_like(ids)
        token_vectors = self._session.run(None, feeds)[0]
        weights = mask[..., None].astype(np.float32)
        pooled = (token_vectors * weights).sum(axis=1) / np.clip(weights.sum(axis=1), 1e-9, None)
        return normalise_rows(pooled)


def normalise_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    normalised: np.ndarray = (matrix / np.clip(norms, 1e-12, None)).astype(np.float32)
    return normalised
