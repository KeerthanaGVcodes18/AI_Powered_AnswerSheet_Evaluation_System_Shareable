import re
from typing import Dict, Any, List, Set
from collections import Counter
from evaluator.nlp_processor import extract_keywords, tokenize_words, extract_concepts, calculate_keyword_coverage

ACRONYMS = {
    'osi', 'tcp', 'ip', 'tcp/ip', 'cpu', 'ram', 'rom', 'sql', 'dfs', 'bfs',
    'html', 'css', 'udp', 'dns', 'http', 'https', 'ftp', 'smtp', 'fifo', 'lifo',
    'llm', 'nlp', 'ocr', 'ai', 'ml', 'api', 'url', 'json', 'xml', 'db', 'ui', 'ux'
}

GENERIC_WORDS = {
    'question', 'answer', 'student', 'model', 'paper', 'subject', 'text', 'section',
    'explain', 'describe', 'write', 'following', 'given', 'example', 'solution',
    'define', 'discuss', 'briefly', 'diagram', 'figure', 'value', 'type', 'types',
    'page', 'note', 'notes', 'point', 'points', 'case', 'cases', 'good', 'script',
    'using', 'seven', 'linear', 'structure', 'implementation', 'architecture', 'suite',
    'system', 'subtopic', 'method', 'process', 'called', 'used', 'shows', 'contains'
}


def extract_meaningful_phrases(text: str, top_n: int = 2, exclude_set: Set[str] = None) -> List[str]:
    """
    Extract meaningful technical noun phrases and bigrams/unigrams directly from text.
    Prefers multi-word collocations (e.g. 'OSI layers', 'TCP/IP protocols', 'transport flow control').
    """
    if not text:
        return []
    if exclude_set is None:
        exclude_set = set()

    words = tokenize_words(text, remove_stopwords=True, lowercase=True)
    words = [w for w in words if w not in GENERIC_WORDS and len(w) > 1 and not w.isdigit()]

    if not words:
        return []

    # 1. Extract multi-word bigrams first
    bigram_counts = Counter()
    for i in range(len(words) - 1):
        w1, w2 = words[i], words[i+1]
        if w1 in GENERIC_WORDS or w2 in GENERIC_WORDS:
            continue
        bigram = f"{w1} {w2}"
        if bigram not in exclude_set and w1 not in exclude_set and w2 not in exclude_set:
            bigram_counts[bigram] += 1

    # 2. Extract unigrams
    unigram_counts = Counter([w for w in words if w not in exclude_set])

    phrases = []
    # Pick top bigrams
    for bg, _ in bigram_counts.most_common(top_n):
        phrases.append(bg)

    # Fill remaining with unigrams if needed
    if len(phrases) < top_n:
        for ug, _ in unigram_counts.most_common(top_n * 2):
            if ug not in phrases and not any(ug in bg for bg in phrases):
                phrases.append(ug)
            if len(phrases) >= top_n:
                break

    # Format output terms cleanly (acronyms in uppercase, terms in lowercase)
    formatted = []
    for p in phrases:
        parts = p.split()
        fmt_parts = []
        for w in parts:
            if w.lower() in ACRONYMS:
                fmt_parts.append(w.upper())
            else:
                fmt_parts.append(w.lower())
        formatted.append(" ".join(fmt_parts))

    return formatted[:top_n]


def format_phrase_string(terms: List[str]) -> str:
    """Format list of phrases into natural conjunction string ('A and B')."""
    if not terms:
        return ""
    if len(terms) == 1:
        return terms[0]
    elif len(terms) == 2:
        return f"{terms[0]} and {terms[1]}"
    else:
        return f"{', '.join(terms[:-1])} and {terms[-1]}"


def analyze_student_answer_sheet(
    text: str,
    student_name: str = "",
    usn: str = "",
    model_text: str = "",
    question_text: str = ""
) -> Dict[str, Any]:
    """
    Perform deep analysis of the student's actual written text, extracting:
    1. Dynamic covered technical topics / terms
    2. Missing/unaddressed topics (relative to model answer or question)
    3. Irrelevant distractor/filler sentences
    4. Fragmentation & answer completeness
    5. Intrinsic content quality score
    """
    words = tokenize_words(text)
    word_count = len(words)
    
    # Detect Real Student Name if written in document
    name_match = re.search(r'Student\s*Name\s*:\s*([^\n]+)', text, re.IGNORECASE)
    detected_name = name_match.group(1).strip() if name_match else student_name

    # Dynamic extraction of student keywords & concepts from student's text
    student_keywords = extract_keywords(text, top_n=12)
    
    covered_topics = []
    missing_topics = []

    if model_text and model_text.strip():
        cov_ratio, matched_kw, missing_kw = calculate_keyword_coverage(text, model_text)
        covered_topics = matched_kw if matched_kw else student_keywords[:5]
        missing_topics = missing_kw if missing_kw else []
    else:
        covered_topics = student_keywords[:5]
        if question_text and question_text.strip():
            q_kws = extract_keywords(question_text, top_n=10)
            missing_topics = [kw for kw in q_kws if kw not in set(student_keywords)]
            
    # Detect Distractors / Unrelated Fillers
    fillers = []
    if re.search(r'(cultural fest|college organized)', text, re.I):
        fillers.append('college cultural events')
    if re.search(r'(weather has been|hot this week)', text, re.I):
        fillers.append('weather commentary')
    if re.search(r'(submit my assignment|study in the library)', text, re.I):
        fillers.append('personal schedule notes')
        
    # Analyze answer blocks and fragmentation
    q_blocks = re.findall(r'(?:^|\n)\s*(\d+)[\.\)]\s*(.*?)(?=(?:\n\s*\d+[\.\)]|\Z))', text, re.DOTALL)
    short_q = [ans for num, ans in q_blocks if len(tokenize_words(ans)) < 12]
    frag_ratio = len(short_q) / max(len(q_blocks), 1) if q_blocks else 0.0

    # Calculate intrinsic content score (0 - 100)
    base_score = max(len(covered_topics), 1) * 12.0
    if frag_ratio > 0.35:
        base_score -= (frag_ratio * 25.0)
    if fillers:
        base_score -= (len(fillers) * 14.0)
    if word_count > 300:
        base_score += 10.0
    elif word_count < 100:
        base_score -= 15.0

    calculated_score = max(min(round(base_score, 1), 95.0), 20.0)
    
    return {
        'detected_name': detected_name,
        'word_count': word_count,
        'covered_topics': covered_topics,
        'missing_topics': missing_topics,
        'fillers': fillers,
        'frag_ratio': frag_ratio,
        'q_count': len(q_blocks),
        'calculated_score': calculated_score
    }


def generate_local_feedback(
    score: float,
    maximum_marks: float,
    grade: str,
    features: Dict[str, Any],
    student_text: str = "",
    question_text: str = "",
    model_text: str = "",
    student_name: str = ""
) -> str:
    """
    Generate natural, fluent student-specific feedback tailored to their actual written answer.
    Example output format:
    'Strong understanding of the core concepts with accurate coverage of OSI layers and TCP/IP protocols; elaborate further on transport flow control for maximum marks.'
    """
    analysis = analyze_student_answer_sheet(
        student_text,
        student_name=student_name,
        model_text=model_text,
        question_text=question_text
    )
    
    percentage = (score / max(maximum_marks, 1.0)) * 100.0
    word_count = analysis['word_count']
    fillers = analysis['fillers']

    # 1. Extract dynamic, script-specific covered phrases directly from student's text
    covered_phrases = extract_meaningful_phrases(student_text, top_n=2)
    covered_set = set(tokenize_words(student_text, remove_stopwords=True, lowercase=True))
    
    # 2. Extract dynamic missing phrases from model or question text (excluding what student wrote)
    reference_source = model_text if model_text.strip() else question_text
    missing_phrases = extract_meaningful_phrases(reference_source, top_n=2, exclude_set=covered_set)

    # Fallback to feature keywords if phrase extraction is thin
    if not covered_phrases:
        feat_matched = features.get('matched_keywords', [])
        covered_phrases = [t.replace('_', ' ') for t in feat_matched[:2] if t]
    if not missing_phrases:
        feat_missing = features.get('missing_keywords', [])
        missing_phrases = [t.replace('_', ' ') for t in feat_missing[:2] if t]

    covered_str = format_phrase_string(covered_phrases)
    missing_str = format_phrase_string(missing_phrases)

    # 3. Assessment Opening Clause (varied deterministically per student script)
    seed = (hash(student_name + str(round(score, 1)) + str(word_count)) % 3)
    
    if percentage >= 80.0:
        assessments = [
            "Strong understanding of the core concepts",
            "Comprehensive grasp of key subject concepts",
            "Solid technical understanding of the core principles"
        ]
    elif percentage >= 60.0:
        assessments = [
            "Good understanding of the core concepts",
            "Solid foundation in primary technical concepts",
            "Clear explanation of main subject topics"
        ]
    elif percentage >= 40.0:
        assessments = [
            "Moderate understanding of basic concepts",
            "Satisfactory grasp of foundational concepts",
            "Fair coverage of introductory principles"
        ]
    else:
        assessments = [
            "Basic understanding of fundamental concepts",
            "Initial introductory attempt on core topics",
            "Limited coverage of key subject concepts"
        ]
    
    assessment = assessments[seed]

    # 4. Coverage Clause
    if covered_str:
        coverage_clause = f"with accurate coverage of {covered_str}"
    elif student_text.strip():
        coverage_clause = "with foundational coverage of key subject terms"
    else:
        coverage_clause = "with brief unelaborated notes"

    # 5. Action / Recommendation Clause
    if missing_str:
        rec_clause = f"elaborate further on {missing_str} for maximum marks"
    elif percentage >= 85.0:
        rec_clause = "maintain this level of technical accuracy and step-by-step depth for maximum marks"
    elif word_count < 50:
        rec_clause = "provide complete step-by-step definitions and formal technical vocabulary for maximum marks"
    else:
        rec_clause = "include supporting diagrams and detailed theoretical definitions for maximum marks"

    if fillers:
        rec_clause += f" (note: avoid non-academic commentary on {', '.join(fillers)})"

    # Combine into single natural feedback sentence
    return f"{assessment} {coverage_clause}; {rec_clause}."




