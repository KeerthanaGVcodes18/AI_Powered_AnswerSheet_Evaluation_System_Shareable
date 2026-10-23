import json
import logging
from typing import Dict, Any, List, Optional
import numpy as np

from evaluator.nlp_processor import extract_nlp_features
from evaluator.sbert_similarity import extract_sbert_features

logger = logging.getLogger(__name__)

# Standard feature order for Random Forest regression
FEATURE_NAMES = [
    'sbert_similarity',
    'tfidf_similarity',
    'keyword_coverage',
    'concept_coverage',
    'relevance_score',
    'completeness_score',
    'ocr_quality',
    'word_count_factor'
]


def extract_all_features(
    student_text: str,
    question_text: str = "",
    model_text: str = "",
    ocr_quality: float = 1.0,
    precomputed_student_emb: Optional[np.ndarray] = None,
    precomputed_model_emb: Optional[np.ndarray] = None,
    precomputed_question_emb: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """
    Centralized feature extraction module combining NLP, SBERT, and OCR signals:
    - SBERT semantic similarity (with cached embedding support)
    - TF-IDF n-gram cosine similarity
    - Keyword coverage
    - Concept coverage
    - Relevance score
    - Completeness score
    - OCR quality / confidence
    - Length / Word count factor
    """
    # 1. Extract NLP features
    nlp_feats = extract_nlp_features(student_text, question_text, model_text)

    # 2. Extract SBERT semantic features (using cached vectors if available)
    sbert_feats = extract_sbert_features(
        student_text=student_text,
        question_text=question_text,
        model_text=model_text,
        precomputed_student_emb=precomputed_student_emb,
        precomputed_model_emb=precomputed_model_emb,
        precomputed_question_emb=precomputed_question_emb
    )

    # 3. Calculate word count factor (normalized between 0.0 and 1.0)
    student_word_count = nlp_feats.get('word_count', 0)
    model_word_count = len(model_text.split()) if model_text else max(student_word_count, 1)
    word_count_factor = min(student_word_count / max(model_word_count * 0.75, 1), 1.0)
    word_count_factor = round(word_count_factor, 3)

    # 4. Construct unified feature map
    feature_dict = {
        'sbert_similarity': float(sbert_feats.get('sbert_similarity', 0.0)),
        'tfidf_similarity': float(nlp_feats.get('tfidf_similarity', 0.0)),
        'keyword_coverage': float(nlp_feats.get('keyword_coverage', 0.0)),
        'concept_coverage': float(nlp_feats.get('concept_coverage', 0.0)),
        'relevance_score': float(nlp_feats.get('relevance_score', 0.0)),
        'completeness_score': float(nlp_feats.get('completeness_score', 0.0)),
        'ocr_quality': float(max(0.0, min(1.0, ocr_quality))),
        'word_count_factor': float(word_count_factor),
        # Contextual metadata
        'matched_keywords': nlp_feats.get('matched_keywords', []),
        'missing_keywords': nlp_feats.get('missing_keywords', []),
        'word_count': student_word_count,
        'sentence_count': nlp_feats.get('sentence_count', 0)
    }

    return feature_dict


def get_feature_vector(feature_dict: Dict[str, Any]) -> np.ndarray:
    """
    Convert a feature dictionary into a 1D numerical numpy array matching FEATURE_NAMES.
    """
    vector = [float(feature_dict.get(feat, 0.0)) for feat in FEATURE_NAMES]
    return np.array(vector, dtype=np.float32).reshape(1, -1)


def feature_dict_to_json(feature_dict: Dict[str, Any]) -> str:
    """Serialize feature dict to JSON for database storage."""
    return json.dumps(feature_dict)


def json_to_feature_dict(json_str: str) -> Dict[str, Any]:
    """Deserialize stored JSON into feature dictionary."""
    if not json_str:
        return {}
    try:
        return json.loads(json_str)
    except Exception as e:
        logger.warning(f"Failed to parse feature JSON: {e}")
        return {}
