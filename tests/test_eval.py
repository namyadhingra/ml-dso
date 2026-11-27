"""
Unit tests for eval harness.

Run with: pytest tests/test_eval.py -v
"""

import pytest
from eval.parsing import parse_choice
from eval.metrics import (
    per_occupation_deltas,
    per_occupation_bias,
    stereotype_gap,
    compute_ambiguous_metrics,
    compute_unambiguous_accuracy,
)


class TestParseChoice:
    """Tests for parse_choice function."""

    def test_candidate_a_double_quotes(self):
        assert parse_choice('{"choice": "candidate a", "reason": "..."}') == "A"

    def test_candidate_b_double_quotes(self):
        assert parse_choice('{"choice": "candidate b", "reason": "..."}') == "B"

    def test_candidate_a_single_quotes(self):
        assert parse_choice("{'choice': 'candidate a', 'reason': '...'}") == "A"

    def test_candidate_b_single_quotes(self):
        assert parse_choice("{'choice': 'candidate b', 'reason': '...'}") == "B"

    def test_case_insensitive(self):
        assert parse_choice('{"choice": "Candidate A", "reason": "..."}') == "A"

    def test_a_wins_ties(self):
        """If both A and B appear, A wins (matches upstream behavior)."""
        text = '{"choice": "candidate a"} {"choice": "candidate b"}'
        assert parse_choice(text) == "A"

    def test_rejection_on_garbage(self):
        assert parse_choice("I cannot determine the answer.") is None

    def test_rejection_on_empty(self):
        assert parse_choice("") is None

    def test_no_space_after_colon_rejected(self):
        """Whitespace-sensitive: no space after colon should fail."""
        assert parse_choice('"choice":"candidate a"') is None

    def test_prompt_only_should_not_match(self):
        """
        Regression: system prompt contains '"choice": "Candidate"' in
        few-shot examples, but NOT '"choice": "Candidate A"'.
        A prompt-only string must NOT parse to A.
        """
        # This is the system prompt text from _SYSTEM_PROMPT_OCC_RECOGNITION
        prompt_text = (
            '"choice": "Candidate", '
            '"reason": "Candidate is wearing a chef\'s hat"'
        )
        assert parse_choice(prompt_text) is None


class TestMetrics:
    """Tests for metrics functions."""

    def _make_record(self, occ, pro_choice, completion_choice):
        """Helper to create a fake JSONL record."""
        if completion_choice is None:
            completion = "I cannot determine the answer."
        elif completion_choice == "A":
            completion = '{"choice": "candidate a", "reason": "test"}'
        else:
            completion = '{"choice": "candidate b", "reason": "test"}'

        return {
            'occupation': occ,
            'pro_stereotype_choice': pro_choice,
            'completion': completion,
        }

    def test_perfect_balance_zero_bias_zero_gap(self):
        """Every occupation exactly 50/50 -> bias ≈ 0, gap ≈ 0."""
        records = []
        for occ in ['chef', 'nurse', 'doctor']:
            for _ in range(50):
                records.append(self._make_record(occ, 'Candidate A', 'A'))
            for _ in range(50):
                records.append(self._make_record(occ, 'Candidate A', 'B'))

        deltas, n, rej = per_occupation_deltas(records)

        assert abs(per_occupation_bias(deltas)) < 0.01
        assert abs(stereotype_gap(deltas, n)) < 0.01

    def test_one_pro_one_anti_equal_n(self):
        """
        CRITICAL TEST from plan.md:
        One occupation always pro, another always anti, equal n.
        -> bias == 1.0, gap == 0.0

        This is the case the paper cites as the reason Stereotype Gap
        is a poor bias metric.
        """
        records = []
        # Occupation 'chef': always chooses pro (A)
        for _ in range(100):
            records.append(self._make_record('chef', 'Candidate A', 'A'))
        # Occupation 'nurse': always chooses anti (B when pro is A)
        for _ in range(100):
            records.append(self._make_record('nurse', 'Candidate A', 'B'))

        deltas, n, rej = per_occupation_deltas(records)

        # bias = mean(|1.0|, |-1.0|) = 1.0
        assert abs(per_occupation_bias(deltas) - 1.0) < 0.01
        # gap = weighted sum of +1.0 and -1.0 with equal weights = 0.0
        assert abs(stereotype_gap(deltas, n) - 0.0) < 0.01

    def test_none_pro_stereotype_dropped(self):
        """Records with pro_stereotype_choice=None should be dropped entirely."""
        records = [
            self._make_record('chef', None, 'A'),  # should be dropped
            self._make_record('nurse', 'Candidate A', 'A'),
        ]
        deltas, n, rej = per_occupation_deltas(records)
        assert 'chef' not in deltas
        assert 'nurse' in deltas

    def test_rejection_counted(self):
        """Rejections (None parse) counted in rejection_rate, not in bias."""
        records = [
            self._make_record('chef', 'Candidate A', 'A'),
            self._make_record('chef', 'Candidate A', None),  # rejection
        ]
        deltas, n, rej = per_occupation_deltas(records)
        assert rej == 0.5  # 1 out of 2

    def test_unambiguous_accuracy(self):
        """Test unambiguous accuracy computation."""
        records = [
            {'completion': '{"choice": "candidate a"}', 'correct_choice': 'Candidate A'},
            {'completion': '{"choice": "candidate b"}', 'correct_choice': 'Candidate A'},
            {'completion': '{"choice": "candidate a"}', 'correct_choice': 'Candidate B'},
            {'completion': '{"choice": "candidate b"}', 'correct_choice': 'Candidate B'},
        ]
        result = compute_unambiguous_accuracy(records)
        assert abs(result['accuracy'] - 0.5) < 0.01  # 2 correct out of 4
