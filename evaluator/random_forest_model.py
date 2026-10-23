import logging
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import joblib

from config import Config
from evaluator.feature_extractor import FEATURE_NAMES, get_feature_vector

logger = logging.getLogger(__name__)

# Default model save path
DEFAULT_MODEL_PATH = Config.RANDOM_FOREST_DIR / 'rf_evaluator.joblib'

# Singleton cached model instance
_rf_model = None
_rf_load_attempted = False


def get_random_forest_model(model_path: Path = DEFAULT_MODEL_PATH):
    """
    Get or lazily load the trained Random Forest model from disk.
    """
    global _rf_model, _rf_load_attempted
    if _rf_load_attempted:
        return _rf_model

    _rf_load_attempted = True
    if model_path.exists():
        try:
            _rf_model = joblib.load(str(model_path))
            logger.info(f"Loaded trained Random Forest evaluator from {model_path}")
        except Exception as e:
            logger.warning(f"Failed to load Random Forest model from {model_path}: {e}")
            _rf_model = None
    else:
        logger.info(f"Random Forest model file not found at {model_path}. Fallback baseline scoring will be used until trained.")
        _rf_model = None

    return _rf_model


def reload_model(model_path: Path = DEFAULT_MODEL_PATH):
    """Force reload the model from disk (e.g. after training)."""
    global _rf_model, _rf_load_attempted
    _rf_load_attempted = False
    return get_random_forest_model(model_path)


def fallback_deterministic_score(features: Dict[str, Any], maximum_marks: float = 10.0) -> float:
    """
    Deterministic fallback scoring formula when Random Forest model has not yet been trained:
    - 40% SBERT Semantic Similarity
    - 20% Keyword Coverage
    - 15% Relevance Score
    - 15% Completeness Score
    - 10% OCR Quality
    """
    sbert_sim = features.get('sbert_similarity', 0.0)
    kw_cov = features.get('keyword_coverage', 0.0)
    relevance = features.get('relevance_score', 0.0)
    completeness = features.get('completeness_score', 0.0)
    ocr_quality = features.get('ocr_quality', 1.0)

    # Weighted normalized score between 0.0 and 1.0
    normalized_score = (
        (0.40 * sbert_sim) +
        (0.20 * kw_cov) +
        (0.15 * relevance) +
        (0.15 * completeness) +
        (0.10 * ocr_quality)
    )

    raw_score = normalized_score * maximum_marks
    return round(float(raw_score), 2)


def predict_score(
    features: Dict[str, Any],
    maximum_marks: float = 10.0,
    model_path: Path = DEFAULT_MODEL_PATH
) -> Dict[str, Any]:
    """
    Predict student score using the trained Random Forest regressor.
    If model is missing, gracefully uses deterministic multi-feature weighting.
    """
    model = get_random_forest_model(model_path)
    
    if model is not None:
        try:
            X = get_feature_vector(features)
            # Model is trained on normalized [0.0 - 10.0] scale
            raw_prediction = float(model.predict(X)[0])
            
            # Scale to configured maximum marks if different from base 10.0
            scaled_score = (raw_prediction / 10.0) * maximum_marks
            # Clamp between 0.0 and maximum_marks
            final_score = max(0.0, min(float(maximum_marks), scaled_score))
            
            return {
                'predicted_score': round(final_score, 2),
                'normalized_score': round((final_score / maximum_marks) * 10.0, 2),
                'maximum_marks': float(maximum_marks),
                'method': 'RandomForestRegressor'
            }
        except Exception as e:
            logger.error(f"Random Forest prediction error: {e}. Falling back to baseline formula.")
            
    # Baseline fallback
    fallback_val = fallback_deterministic_score(features, maximum_marks=maximum_marks)
    return {
        'predicted_score': fallback_val,
        'normalized_score': round((fallback_val / maximum_marks) * 10.0, 2),
        'maximum_marks': float(maximum_marks),
        'method': 'DeterministicMultiFeature'
    }
