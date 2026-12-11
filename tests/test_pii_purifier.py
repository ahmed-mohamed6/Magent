"""Tests for the Presidio + GLiNER PII purifier and pii_purifier_node integration."""

from __future__ import annotations

from src.magent.graph.guardrail_config import GuardrailConfig
from src.magent.graph.guarded_graph import build_guarded_graph
from src.magent.graph.nodes.input_guardrail import pii_purifier_node
from src.magent.guardrails.pii_purifier import (
    PurifyResult,
    get_analyzer,
    purify,
    restore,
    route_input,
)


def test_analyzer_singleton():
    assert get_analyzer() is get_analyzer()


def test_purify_and_restore_healthcare_identifiers():
    text = (
        "Patient: Robert Johnson, DOB: 04/12/1982, MRN: #4928190, "
        "SSN: 123-45-6789, email: robert.j@example.com, phone: 01012345678."
    )
    res = purify(text)
    assert isinstance(res, PurifyResult)
    for sensitive in (
        "Robert Johnson",
        "4928190",
        "123-45-6789",
        "robert.j@example.com",
        "01012345678",
    ):
        assert sensitive not in res.text

    assert len(res.mapping) >= 4
    assert restore(res.text, res.mapping) == text


def test_purify_reuses_placeholder_for_duplicate_values():
    text = "Email a@b.com and CC a@b.com please."
    res = purify(text)
    assert res.text.count("[EMAIL_1]") == 2
    assert res.mapping == {"[EMAIL_1]": "a@b.com"}
    assert restore(res.text, res.mapping) == text


def test_purify_masks_credentials_and_egyptian_national_id():
    text = "National ID 29901011234567 with api_key=sk_live_1234567890abcdef"
    res = purify(text)
    assert "29901011234567" not in res.text
    assert "sk_live_1234567890abcdef" not in res.text
    assert restore(res.text, res.mapping) == text


def test_purify_preserves_safe_clinical_text():
    text = "What are the first-line treatments for type 2 diabetes?"
    res = purify(text)
    assert res.text == text
    assert res.mapping == {}
    assert res.entities == []


def test_route_input_returns_purify_result():
    res = route_input("Contact me at user@test.org", classifier_label="contains_pii")
    assert isinstance(res, PurifyResult)
    assert "user@test.org" not in res.text
    assert res.mapping == {"[EMAIL_1]": "user@test.org"}


def test_pii_purifier_node_ablation_disable():
    raw = "My SSN is 123-45-6789"
    cfg = {"configurable": {"guardrails": GuardrailConfig(enable_pii_purifier=False)}}
    out = pii_purifier_node({"sanitized_input": raw}, cfg)
    assert out == {}
