"""
Semantic encoder and compression utilities for Fair Adaptive Embedding LinUCB.

This file contains the mature frozen semantic encoder phi and the fixed W1
compression layer construction.

Recommended real pipeline:
    x_t -> phi(x_t) = u_t in R^768
    h_t = W1 (u_t - mean_u) in R^192
    z_t = P_t h_t in R^{m_b}

The algorithm class expects h_t = W1 u_t. To support PCA centering, this file
provides CenteredEncoder, which returns u_t - mean_u.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


Array = np.ndarray


class SentenceTransformerPhi:
    """
    Frozen sentence-transformer semantic encoder phi.

    Example model choices:
        - "sentence-transformers/all-mpnet-base-v2"   # 768-dim, strong classic model
        - "BAAI/bge-base-en-v1.5"                    # 768-dim, strong BGE model
        - "sentence-transformers/all-MiniLM-L6-v2"   # 384-dim, faster but smaller

    Input can be a string or a dictionary. Dictionaries are converted into a
    structured text string using sorted keys.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-mpnet-base-v2",
        device: Optional[str] = None,
        normalize_embeddings: bool = True,
        batch_size: int = 32,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for SentenceTransformerPhi. "
                "Install it with: pip install sentence-transformers"
            ) from exc

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.normalize_embeddings = bool(normalize_embeddings)
        self.batch_size = int(batch_size)
        self.output_dim = int(self.model.get_sentence_embedding_dimension())

    def context_to_text(self, x: Any) -> str:
        """
        Convert a raw context into text before embedding.

        For your real application, you can customize this method to include
        patient state, conversation history, medical intent, or other metadata.
        """
        if isinstance(x, str):
            return x

        if isinstance(x, dict):
            parts: List[str] = []

            for key in sorted(x.keys()):
                parts.append(f"{key}: {x[key]}")

            return " | ".join(parts)

        return str(x)

    def __call__(self, x: Any) -> Array:
        """Encode a single context."""
        embeddings = self.encode_batch([x])
        return embeddings[0]

    def encode_batch(self, contexts: Sequence[Any]) -> Array:
        """Encode many contexts at once."""
        texts = []

        for x in contexts:
            texts.append(self.context_to_text(x))

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        return embeddings.astype(np.float64)


class CenteredEncoder:
    """
    Wrap a base encoder so that it returns centered embeddings.

    PCA compression uses:

        h = W1 (u - mean_u)

    The bandit class uses:

        h = W1 u

    Therefore this wrapper makes the algorithm's call equivalent to PCA
    transformation by returning u - mean_u.
    """

    def __init__(self, base_encoder: Any, mean_u: Array) -> None:
        self.base_encoder = base_encoder
        self.mean_u = np.asarray(mean_u, dtype=np.float64).reshape(-1)
        self.output_dim = int(self.mean_u.shape[0])

    def __call__(self, x: Any) -> Array:
        u = np.asarray(self.base_encoder(x), dtype=np.float64).reshape(-1)
        return u - self.mean_u

    def encode_batch(self, contexts: Sequence[Any]) -> Array:
        U = self.base_encoder.encode_batch(contexts)
        return U - self.mean_u.reshape(1, -1)


class IdentityEncoder:
    """
    Simple encoder for synthetic tests.

    This is not the real semantic encoder. It is useful when the context is
    already a numeric vector.
    """

    def __init__(self, output_dim: Optional[int] = None) -> None:
        self.output_dim = output_dim

    def __call__(self, x: Any) -> Array:
        arr = np.asarray(x, dtype=np.float64).reshape(-1)
        if self.output_dim is None:
            self.output_dim = int(arr.shape[0])
        return arr

    def encode_batch(self, contexts: Sequence[Any]) -> Array:
        rows = []
        for x in contexts:
            rows.append(self(x))
        return np.vstack(rows).astype(np.float64)



def build_random_W1(input_dim: int, h_dim: int = 192, seed: int = 0) -> Array:
    """
    Build a fixed Gaussian random projection W1.

    Shape:
        W1 in R^{h_dim x input_dim}

    This is useful for fast tests or when you do not have enough warm-start
    contexts to fit PCA.
    """
    rng = np.random.default_rng(seed)

    W1 = rng.normal(
        loc=0.0,
        scale=1.0 / np.sqrt(float(h_dim)),
        size=(h_dim, input_dim),
    )

    return W1.astype(np.float64)



def make_P_init(embed_dim: int, h_dim: int = 192, seed: int = 0) -> Array:
    """
    Initialize P_1 in R^{embed_dim x h_dim}.

    Usually embed_dim is small, for example 4, 6, or 8.
    """
    rng = np.random.default_rng(seed)

    P_init = rng.normal(
        loc=0.0,
        scale=1.0 / np.sqrt(float(h_dim)),
        size=(embed_dim, h_dim),
    )

    return P_init.astype(np.float64)



def fit_pca_W1(
    base_encoder: Any,
    training_contexts: Sequence[Any],
    h_dim: int = 192,
    save_path: Optional[str] = None,
) -> Tuple[Array, Array, Any]:
    """
    Fit W1 using PCA on frozen semantic embeddings.

    Suppose U is the matrix of semantic embeddings. sklearn PCA uses:

        H = (U - mean_u) @ components_.T

    Therefore:

        W1 = components_

    and:

        h_t = W1 (u_t - mean_u)

    Parameters
    ----------
    base_encoder:
        Encoder with encode_batch method.

    training_contexts:
        Warm-start contexts used to fit PCA.

    h_dim:
        Compressed dimension, usually 192.

    save_path:
        Optional path to save W1, mean_u, and PCA object.

    Returns
    -------
    W1:
        Matrix with shape (h_dim, input_dim).

    mean_u:
        PCA centering vector with shape (input_dim,).

    pca:
        Fitted sklearn PCA object.
    """
    try:
        from sklearn.decomposition import PCA
    except ImportError as exc:
        raise ImportError(
            "scikit-learn is required for fit_pca_W1. Install it with: pip install scikit-learn"
        ) from exc

    if len(training_contexts) == 0:
        raise ValueError("training_contexts cannot be empty.")

    U = base_encoder.encode_batch(training_contexts)
    U = np.asarray(U, dtype=np.float64)

    input_dim = int(U.shape[1])
    n_samples = int(U.shape[0])
    max_components = min(n_samples, input_dim)

    if h_dim > max_components:
        raise ValueError(
            f"h_dim={h_dim} is too large. It must be <= min(n_samples, input_dim)={max_components}."
        )

    pca = PCA(n_components=h_dim)
    pca.fit(U)

    W1 = pca.components_.astype(np.float64)
    mean_u = pca.mean_.astype(np.float64)

    if save_path is not None:
        try:
            import joblib
        except ImportError as exc:
            raise ImportError("joblib is required for saving PCA. Install it with: pip install joblib") from exc

        obj: Dict[str, Any] = {
            "W1": W1,
            "mean_u": mean_u,
            "pca": pca,
        }
        joblib.dump(obj, save_path)

    return W1, mean_u, pca



def load_pca_W1(path: str) -> Tuple[Array, Array, Any]:
    """Load W1, mean_u, and PCA object saved by fit_pca_W1."""
    try:
        import joblib
    except ImportError as exc:
        raise ImportError("joblib is required for loading PCA. Install it with: pip install joblib") from exc

    obj = joblib.load(path)
    return obj["W1"], obj["mean_u"], obj["pca"]



def get_encoder_output_dim(encoder: Any, example_context: Optional[Any] = None) -> int:
    """
    Return output dimension for an encoder.

    If encoder.output_dim exists, use it. Otherwise encode example_context.
    """
    if hasattr(encoder, "output_dim") and encoder.output_dim is not None:
        return int(encoder.output_dim)

    if example_context is None:
        raise ValueError("example_context is required when encoder.output_dim is unavailable.")

    u = np.asarray(encoder(example_context), dtype=np.float64).reshape(-1)
    return int(u.shape[0])
