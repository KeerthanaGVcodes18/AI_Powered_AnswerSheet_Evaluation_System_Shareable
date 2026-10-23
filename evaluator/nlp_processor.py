import re
import math
import logging
from collections import Counter
from typing import List, Set, Dict, Any, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

STOP_WORDS = {
    'a', 'about', 'above', 'after', 'again', 'against', 'all', 'am', 'an', 'and',
    'any', 'are', 'aren\'t', 'as', 'at', 'be', 'because', 'been', 'before', 'being',
    'below', 'between', 'both', 'but', 'by', 'can\'t', 'cannot', 'could', 'couldn\'t',
    'did', 'didn\'t', 'do', 'does', 'doesn\'t', 'doing', 'don\'t', 'down', 'during',
    'each', 'few', 'for', 'from', 'further', 'had', 'hadn\'t', 'has', 'hasn\'t',
    'have', 'haven\'t', 'having', 'he', 'her', 'here', 'hers', 'herself', 'him',
    'himself', 'his', 'how', 'i', 'if', 'in', 'into', 'is', 'isn\'t', 'it', 'it\'s',
    'its', 'itself', 'let\'s', 'me', 'more', 'most', 'mustn\'t', 'my', 'myself',
    'no', 'nor', 'not', 'of', 'off', 'on', 'once', 'only', 'or', 'other', 'ought',
    'our', 'ours', 'ourselves', 'out', 'over', 'own', 'same', 'shan\'t', 'she',
    'should', 'shouldn\'t', 'so', 'some', 'such', 'than', 'that', 'the', 'their',
    'theirs', 'them', 'themselves', 'then', 'there', 'these', 'they', 'this', 'those',
    'through', 'to', 'too', 'under', 'until', 'up', 'very', 'was', 'wasn\'t', 'we',
    'were', 'weren\'t', 'what', 'when', 'where', 'which', 'while', 'who', 'whom',
    'why', 'with', 'won\'t', 'would', 'wouldn\'t', 'you', 'your', 'yours', 'yourself',
    'yourselves'
}


def clean_and_normalize(text: str) -> str:
    """Normalize text while strictly preserving academic / technical symbols and case context."""
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def tokenize_words(text: str, remove_stopwords: bool = False, lowercase: bool = True) -> List[str]:
    """
    Tokenize text into words / technical tokens (preserving terms like 'c++', 'tcp/ip', 'o(n)').
    """
    if not text:
        return []
    
    raw_tokens = re.findall(r'\b[A-Za-z0-9_+#.-]+\b', text.lower() if lowercase else text)
    if remove_stopwords:
        return [t for t in raw_tokens if t.lower() not in STOP_WORDS and len(t) > 1]
    return raw_tokens


def tokenize_sentences(text: str) -> List[str]:
    """Split text into distinct sentences."""
    if not text:
        return []
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if s.strip()]


def extract_keywords(text: str, top_n: int = 15) -> List[str]:
    """
    Extract key domain terms and high-frequency content words from text.
    """
    words = tokenize_words(text, remove_stopwords=True, lowercase=True)
    if not words:
        return []
    counts = Counter(words)
    return [word for word, _ in counts.most_common(top_n)]


def extract_concepts(text: str) -> Set[str]:
    """
    Extract academic concepts and multi-word n-grams (unigrams + bigrams)
    representing specific technical phrases (e.g. 'virtual memory', 'cpu scheduling').
    """
    words = tokenize_words(text, remove_stopwords=True, lowercase=True)
    if not words:
        return set()

    concepts = set(words)
    for i in range(len(words) - 1):
        bigram = f"{words[i]} {words[i+1]}"
        concepts.add(bigram)

    return concepts


def calculate_keyword_coverage(student_text: str, model_text: str) -> Tuple[float, List[str], List[str]]:
    """
    Calculate the proportion of model answer keywords present in the student answer.
    Returns (coverage_ratio [0.0 - 1.0], matched_keywords, missing_keywords).
    """
    model_keywords = extract_keywords(model_text, top_n=20)
    if not model_keywords:
        return 1.0, [], []

    student_words = set(tokenize_words(student_text, remove_stopwords=True, lowercase=True))
    matched = [kw for kw in model_keywords if kw in student_words]
    missing = [kw for kw in model_keywords if kw not in student_words]

    coverage = len(matched) / len(model_keywords) if model_keywords else 0.0
    return round(coverage, 3), matched, missing


def calculate_concept_coverage(student_text: str, model_text: str) -> float:
    """
    Measure overlap of technical concepts and multi-word phrases.
    """
    model_concepts = extract_concepts(model_text)
    if not model_concepts:
        return 1.0

    student_concepts = extract_concepts(student_text)
    overlap = model_concepts.intersection(student_concepts)

    coverage = len(overlap) / len(model_concepts) if model_concepts else 0.0
    return round(coverage, 3)


def calculate_tfidf_similarity(text1: str, text2: str) -> float:
    """Calculate TF-IDF / N-gram cosine similarity between two text blocks."""
    if not text1.strip() or not text2.strip():
        return 0.0
    try:
        vectorizer = TfidfVectorizer(
            stop_words='english',
            ngram_range=(1, 2),
            sublinear_tf=True
        )
        tfidf_matrix = vectorizer.fit_transform([text1, text2])
        sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        return round(float(sim), 3)
    except Exception as e:
        logger.warning(f"TF-IDF similarity calculation error: {e}")
        return 0.0


def calculate_relevance(student_text: str, question_text: str, model_text: str) -> float:
    """
    Assess whether the student answer directly addresses the question and model answer.
    Combines keyword overlap and TF-IDF similarity.
    """
    if not student_text.strip():
        return 0.0

    kw_cov, _, _ = calculate_keyword_coverage(student_text, model_text if model_text.strip() else question_text)
    tfidf_sim = calculate_tfidf_similarity(student_text, model_text if model_text.strip() else question_text)
    
    # Blended relevance metric
    relevance = (0.5 * kw_cov) + (0.5 * tfidf_sim)
    return round(relevance, 3)


def calculate_completeness(student_text: str, model_text: str) -> float:
    """
    Evaluate completeness based on word length ratio and concept density.
    """
    if not student_text.strip() or not model_text.strip():
        return 0.0

    student_words = len(tokenize_words(student_text, remove_stopwords=True))
    model_words = len(tokenize_words(model_text, remove_stopwords=True))

    if model_words == 0:
        return 1.0

    # Length adequacy factor relative to key content words
    length_ratio = min(student_words / max(model_words * 0.7, 1), 1.0)
    kw_cov, _, _ = calculate_keyword_coverage(student_text, model_text)

    completeness = (0.4 * length_ratio) + (0.6 * kw_cov)
    return round(completeness, 3)


def extract_nlp_features(student_text: str, question_text: str = "", model_text: str = "") -> Dict[str, Any]:
    """
    Comprehensive feature extraction generating all NLP metrics for evaluation and ML models.
    """
    student_clean = clean_and_normalize(student_text)
    question_clean = clean_and_normalize(question_text)
    model_clean = clean_and_normalize(model_text)

    student_tokens = tokenize_words(student_clean)
    student_sentences = tokenize_sentences(student_clean)

    word_count = len(student_tokens)
    sentence_count = len(student_sentences)
    unique_words = len(set(student_tokens))
    lexical_diversity = round(unique_words / word_count, 3) if word_count > 0 else 0.0

    # Calculate comparative metrics
    keyword_cov, matched_kw, missing_kw = calculate_keyword_coverage(student_clean, model_clean)
    concept_cov = calculate_concept_coverage(student_clean, model_clean)
    tfidf_sim = calculate_tfidf_similarity(student_clean, model_clean)
    relevance = calculate_relevance(student_clean, question_clean, model_clean)
    completeness = calculate_completeness(student_clean, model_clean)

    return {
        'word_count': word_count,
        'sentence_count': sentence_count,
        'lexical_diversity': lexical_diversity,
        'keyword_coverage': keyword_cov,
        'concept_coverage': concept_cov,
        'tfidf_similarity': tfidf_sim,
        'relevance_score': relevance,
        'completeness_score': completeness,
        'matched_keywords': matched_kw,
        'missing_keywords': missing_kw
    }
