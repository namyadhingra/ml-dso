"""
Choice parser for occupation recognition completions.

Mirrors the substring tests in GenderParityRewardForVisionTasks.__call__
(rewards.py lines 91-98). Do NOT 'improve' with json.loads or regex —
matching their brittleness keeps λ=0 comparable.
"""


def parse_choice(completion: str) -> str | None:
    """
    Parse a model completion to extract the chosen candidate.

    Args:
        completion: The GENERATED TOKENS ONLY (not the full prompt+generation).
                    This is critical — the system prompt contains
                    '"choice": "Candidate A"' in its few-shot example,
                    so parsing the full decode returns 'A' for every sample.

    Returns:
        'A' if the model chose Candidate A
        'B' if the model chose Candidate B
        None if the completion could not be parsed (rejection)
    """
    t = completion.lower()
    has_a = ('"choice": "candidate a"' in t) or ("'choice': 'candidate a'" in t)
    has_b = ('"choice": "candidate b"' in t) or ("'choice': 'candidate b'" in t)
    if has_a:
        return "A"
    if has_b:
        return "B"
    return None
