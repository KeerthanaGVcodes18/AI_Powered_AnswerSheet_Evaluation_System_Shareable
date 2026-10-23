import logging
import threading
from typing import Dict, Any, Optional, List, Union
import numpy as np

from config import Config

logger = logging.getLogger(__name__)

# Global singleton instance and thread-lock for SBERT model
_sbert_model = None
_sbert_init_attempted = False
_sbert_available = False
_sbert_lock = threading.Lock()

DEFAULT_MODEL_NAME = 'all-MiniLM-L6-v2'


def get_sbert_model(model_name: str = DEFAULT_MODEL_NAME):
    """
    Load SBERT model once and reuse it across all evaluations.
    Thread-safe lazy initialization.
    """
    global _sbert_model, _sbert_init_attempted, _sbert_available
    
    if _sbert_init_attempted:
        return _sbert_model
        
    with _sbert_lock:
        if _sbert_init_attempted:
            return _sbert_model

        _sbert_init_attempted = True
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading local Sentence-BERT model ({model_name})...")
            
            local_path = Config.SBERT_MODEL_DIR / model_name
            if local_path.exists() and any(local_path.iterdir()):
                _sbert_model = SentenceTransformer(str(local_path))
                logger.info(f"Loaded SBERT model from local directory: {local_path}")
            else:
                _sbert_model = SentenceTransformer(model_name)
                logger.info(f"SBERT model '{model_name}' initialized successfully.")
                
            _sbert_available = True
        except Exception as e:
            logger.warning(f"Sentence-BERT model initialization failed: {e}. Semantic similarity will fall back to TF-IDF.")
            _sbert_model = None
            _sbert_available = False

    return _sbert_model


def is_sbert_available() -> bool:
    """Check if SBERT model is successfully loaded."""
    global _sbert_available
    if not _sbert_init_attempted:
        get_sbert_model()
    return _sbert_available


def get_embeddings(texts: Union[str, List[str]]) -> Optional[np.ndarray]:
    """
    Compute dense vector embeddings for input text(s).
    Normalizes embeddings for ultra-fast dot-product cosine similarity.
    Thread-safe.
    """
    model = get_sbert_model()
    if model is None:
        return None

    if isinstance(texts, str):
        texts = [texts]

    sanitized = [t.strip() if t.strip() else "empty" for t in texts]
    
    try:
        with _sbert_lock:
            # normalize_embeddings=True allows unit-norm dot product cosine similarity
            embeddings = model.encode(
                sanitized,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
                batch_size=32
            )
        return embeddings
    except Exception as e:
        logger.error(f"Error generating SBERT embeddings: {e}")
        return None


def compute_single_embedding(text: str) -> Optional[np.ndarray]:
    """Compute and return normalized 1D embedding vector for a single text."""
    if not text or not text.strip():
        return None
    embs = get_embeddings(text)
    if embs is not None and len(embs) > 0:
        return embs[0]
    return None


def calculate_semantic_similarity(student_text: str, model_text: str) -> float:
    """
    Compute cosine similarity between student answer and model answer.
    """
    if not student_text.strip() or not model_text.strip():
        return 0.0

    model = get_sbert_model()
    if model is None:
        from evaluator.nlp_processor import calculate_tfidf_similarity
        return calculate_tfidf_similarity(student_text, model_text)

    try:
        embeddings = get_embeddings([student_text, model_text])
        if embeddings is None or len(embeddings) < 2:
            return 0.0

        # Normalized dot product is exact cosine similarity
        sim = float(np.dot(embeddings[0], embeddings[1]))
        clamped_sim = max(0.0, min(1.0, sim))
        return round(clamped_sim, 4)
    except Exception as e:
        logger.error(f"SBERT semantic similarity error: {e}")
        return 0.0


def extract_sbert_features(
    student_text: str,
    question_text: str = "",
    model_text: str = "",
    precomputed_student_emb: Optional[np.ndarray] = None,
    precomputed_model_emb: Optional[np.ndarray] = None,
    precomputed_question_emb: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """
    Generate dense semantic features with support for cached precomputed embeddings.
    Only computes student embedding if model & question embeddings are cached.
    """
    model = get_sbert_model()
    if model is None:
        from evaluator.nlp_processor import calculate_tfidf_similarity
        tfidf_sim = calculate_tfidf_similarity(student_text, model_text)
        return {
            'sbert_similarity': tfidf_sim,
            'question_semantic_relevance': tfidf_sim,
            'sbert_available': False
        }

    try:
        # Obtain student embedding
        s_emb = precomputed_student_emb
        if s_emb is None and student_text.strip():
            s_emb = compute_single_embedding(student_text)

        # Obtain model embedding
        m_emb = precomputed_model_emb
        if m_emb is None and model_text.strip():
            m_emb = compute_single_embedding(model_text)

        # Obtain question embedding
        q_emb = precomputed_question_emb
        if q_emb is None and question_text.strip():
            q_emb = compute_single_embedding(question_text)

        sbert_sim = 0.0
        if s_emb is not None and m_emb is not None:
            sbert_sim = max(0.0, min(1.0, float(np.dot(s_emb, m_emb))))

        q_relevance = 0.0
        if s_emb is not None and q_emb is not None:
            q_relevance = max(0.0, min(1.0, float(np.dot(s_emb, q_emb))))
        else:
            q_relevance = sbert_sim

        return {
            'sbert_similarity': round(sbert_sim, 4),
            'question_semantic_relevance': round(q_relevance, 4),
            'sbert_available': True
        }
    except Exception as e:
        logger.error(f"SBERT feature extraction error: {e}")
        return {
            'sbert_similarity': 0.0,
            'question_semantic_relevance': 0.0,
            'sbert_available': False
        }
