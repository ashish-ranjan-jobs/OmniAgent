from __future__ import annotations

import pytest

from app.llm.client import coerce_bool, parse_json


def test_plain_json():
    assert parse_json('{"a": 1}') == {"a": 1}


def test_fenced_json():
    assert parse_json('```json\n{"a": [1, 2]}\n```') == {"a": [1, 2]}


def test_json_with_prose():
    assert parse_json('Sure! Here it is: {"a": true} hope that helps') == {"a": True}


def test_no_json_returns_none():
    assert parse_json("no json here at all") is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (True, True),
        (False, False),
        (1, True),
        (0, False),
        ("true", True),
        ("TRUE", True),
        (" yes ", True),
        ("1", True),
        ("false", False),
        ("FALSE", False),
        ("no", False),
        ("0", False),
        ("maybe", None),
        ("", None),
        (2, None),
        (-1, None),
        (None, None),
        ([], None),
    ],
)
def test_coerce_bool_table(raw, expected):
    assert coerce_bool(raw) is expected
