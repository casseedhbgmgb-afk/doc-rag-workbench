from functools import lru_cache
import os

from sentence_transformers import SentenceTransformer
import torch
from transformers.modeling_utils import ModuleUtilsMixin

from app.core.config import get_settings

settings = get_settings()

EXPECTED_DIM = int(os.getenv("EMBEDDING_DIM", str(settings.embedding_dim)))
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "Orange/orange-nomic-v1.5-1536")
BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "16"))


def _ensure_extended_attention_mask_compat() -> None:
    """Restore get_extended_attention_mask for transformers>=5.x custom remote models."""
    if hasattr(ModuleUtilsMixin, "get_extended_attention_mask"):
        return

    def get_extended_attention_mask(
        self,
        attention_mask: torch.Tensor,
        input_shape: tuple[int, ...],
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        if dtype is None:
            dtype = getattr(self, "dtype", torch.float32)
        if attention_mask.dim() == 3:
            extended_attention_mask = attention_mask[:, None, :, :]
        elif attention_mask.dim() == 2:
            extended_attention_mask = attention_mask[:, None, None, :]
        else:
            raise ValueError(
                f"Wrong shape for input_ids (shape {input_shape}) or attention_mask (shape {attention_mask.shape})"
            )
        extended_attention_mask = extended_attention_mask.to(dtype=dtype)
        extended_attention_mask = (1.0 - extended_attention_mask) * torch.finfo(dtype).min
        return extended_attention_mask

    ModuleUtilsMixin.get_extended_attention_mask = get_extended_attention_mask


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Lazily load and cache the sentence-transformers embedding model."""
    _ensure_extended_attention_mask_compat()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer(MODEL_NAME, device=device, trust_remote_code=True)


def embed_texts_sync(texts: list[str]) -> list[list[float]]:
    """Compute normalized embedding vectors for a list of text chunks."""
    if not texts:
        return []

    model = get_embedding_model()
    cleaned_texts = [t if t and t.strip() else " " for t in texts]

    vectors = model.encode(
        cleaned_texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    result: list[list[float]] = []
    for vec in vectors:
        vec_list = [float(x) for x in vec.tolist()]
        if len(vec_list) != EXPECTED_DIM:
            raise ValueError(
                f"Embedding dimension mismatch: got {len(vec_list)}, expected {EXPECTED_DIM} "
                f"for model '{MODEL_NAME}'."
            )
        result.append(vec_list)
    return result
