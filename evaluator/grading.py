from typing import Dict, Any

# Standard configurable grade boundaries based on percentage
DEFAULT_GRADE_THRESHOLDS = [
    (90.0, 'A+', 'Outstanding'),
    (80.0, 'A',  'Excellent'),
    (70.0, 'B+', 'Very Good'),
    (60.0, 'B',  'Good'),
    (50.0, 'C',  'Average'),
    (40.0, 'D',  'Pass'),
    (0.0,  'F',  'Fail')
]


def calculate_grade(score: float, maximum_marks: float = 10.0) -> str:
    """
    Calculate letter grade from awarded score and maximum marks.
    Returns: 'A+', 'A', 'B+', 'B', 'C', 'D', or 'F'.
    """
    if maximum_marks <= 0:
        return 'F'

    percentage = (score / maximum_marks) * 100.0
    percentage = max(0.0, min(100.0, percentage))

    for threshold, grade, _ in DEFAULT_GRADE_THRESHOLDS:
        if percentage >= threshold:
            return grade

    return 'F'


def get_grade_details(score: float, maximum_marks: float = 10.0) -> Dict[str, Any]:
    """
    Return comprehensive grade details including letter grade, percentage, and qualitative descriptor.
    """
    percentage = round((score / max(maximum_marks, 1.0)) * 100.0, 1)
    percentage = max(0.0, min(100.0, percentage))

    for threshold, grade, descriptor in DEFAULT_GRADE_THRESHOLDS:
        if percentage >= threshold:
            return {
                'grade': grade,
                'percentage': percentage,
                'descriptor': descriptor
            }

    return {
        'grade': 'F',
        'percentage': percentage,
        'descriptor': 'Fail'
    }
