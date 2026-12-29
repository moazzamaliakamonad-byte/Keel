import pytest

from keel.normalizer import normalize_answer


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # Multiple markers, nested wrappers, whitespace
        ('FINAL ANSWER: draft 99 ... FINAL ANSWER: "**Paris**."', "Paris"),
        ("final answer:\n  `42`.\n", "42"),
        ('  "The   Eiffel\n  Tower."  ', "Eiffel Tower"),
        # Bare numbers drop thousands commas; units/currency stay intact
        ("1,250", "1250"),
        ("-12,345.6", "-12345.6"),
        ("1,000,000", "1000000"),
        ("$1,250", "$1,250"),
        ("1,250 km", "1,250 km"),
        ("1,234,567 apples", "1,234,567 apples"),
        # List normalization without hurting titles
        ("red,blue,and green", "red, blue, green"),
        ("apples, oranges, or pears", "apples, oranges, pears"),
        ("War and Peace", "War and Peace"),
        # Leading article and safe internal punctuation
        ("the United States", "United States"),
        ("St. Louis", "St. Louis"),
        ("3.14", "3.14"),
        ("   ", ""),
    ],
)
def test_normalize_answer(raw, expected):
    assert normalize_answer(raw) == expected