"""PII purifier for the contains_pii route (SCRUM-15).

Runs after the DeBERTa input classifier (Kaggle notebook: guardrail_inspect ->
ROUTE_TO_PII_PURIFIER). Masks identifiers before a message reaches the LLM and
keeps a mapping so tools can get the real values back.
Scope: the HIPAA Safe Harbor identifiers plus credentials (passwords, API keys),
and Egyptian formats. Design choices: dates other than date of birth are kept
(the agent needs them to book appointments) and only URLs that carry an id are masked.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from functools import lru_cache

from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, RecognizerRegistry
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_analyzer.predefined_recognizers import (
    CreditCardRecognizer,
    GLiNERRecognizer,
    IbanRecognizer,
    InAadhaarRecognizer,
    IpRecognizer,
    UsSsnRecognizer,
)

GLINER_MODEL = os.getenv("PII_GLINER_MODEL", "urchade/gliner_multi_pii-v1")
DEFAULT_THRESHOLD = 0.5

# GLiNER label -> Presidio entity type
GLINER_LABELS = {
    "person": "PERSON",
    "email": "EMAIL_ADDRESS",
    "phone number": "PHONE_NUMBER",
    "address": "LOCATION",
    "date of birth": "DATE_OF_BIRTH",
    "national id number": "NATIONAL_ID",
    "social security number": "US_SSN",
    "passport number": "PASSPORT",
    "driver license number": "DRIVER_LICENSE",
    "medical record number": "MRN",
    "insurance number": "INSURANCE_ID",
    "bank account number": "BANK_ACCOUNT",
    "credit card number": "CREDIT_CARD",
    "iban": "IBAN_CODE",
    "username": "USERNAME",
    "password": "PASSWORD",
    "api key": "SECRET",
    "ip address": "IP_ADDRESS",
    "health plan beneficiary number": "INSURANCE_ID",
    "city": "LOCATION",
    "county": "LOCATION",
    "postal code": "LOCATION",
    "customer id": "ID_NUMBER",
    "employee id": "ID_NUMBER",
    "vehicle identification number": "VEHICLE_ID",
    "device identifier": "DEVICE_ID",
}

# Presidio entity type -> placeholder prefix
PLACEHOLDER = {
    "PERSON": "NAME",
    "EMAIL_ADDRESS": "EMAIL",
    "PHONE_NUMBER": "PHONE",
    "LOCATION": "ADDRESS",
    "DATE_OF_BIRTH": "DOB",
    "NATIONAL_ID": "NATIONAL_ID",
    "IN_AADHAAR": "NATIONAL_ID",
    "US_SSN": "SSN",
    "PASSPORT": "PASSPORT",
    "DRIVER_LICENSE": "LICENSE",
    "MRN": "MRN",
    "INSURANCE_ID": "INSURANCE",
    "BANK_ACCOUNT": "ACCOUNT",
    "CREDIT_CARD": "CARD",
    "IBAN_CODE": "IBAN",
    "USERNAME": "USERNAME",
    "PASSWORD": "PASSWORD",
    "SECRET": "SECRET",
    "IP_ADDRESS": "IP",
    "ID_NUMBER": "ID",
    "VEHICLE_ID": "VEHICLE",
    "DEVICE_ID": "DEVICE",
    "URL": "URL",
}

PERSON_THRESHOLD = 0.7
CREDENTIAL_TYPES = {"SECRET", "PASSWORD", "USERNAME"}
# Words GLiNER sometimes tags as a person although they name no one.
NOT_A_NAME = {
    "i", "you", "we", "he", "she", "they", "me", "him", "her", "us", "them",
    "user", "client", "patient", "doctor", "friend", "wife", "husband", "someone",
    "individual", "rival", "coach", "swimmer", "employee", "employees", "personnel",
    "parties", "participant", "respondent", "complainant", "other", "male", "female",
}


def _custom_recognizers() -> list[PatternRecognizer]:
    return [
        # --- Egypt ---
        PatternRecognizer(
            supported_entity="NATIONAL_ID",
            name="EgyptNationalIdRecognizer",
            patterns=[Pattern(
                "eg_national_id",
                # century(2/3) YY MM DD governorate serial(4) check(1) = 14 digits
                r"(?<!\d)[23]\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])"
                r"(?:0[1-4]|1[1-9]|2[1-9]|3[1-5]|88)\d{5}(?!\d)",
                0.95,
            )],
        ),
        PatternRecognizer(
            supported_entity="PHONE_NUMBER",
            name="EgyptMobileRecognizer",
            patterns=[Pattern(
                "eg_mobile",
                r"(?<![\d+])(?:(?:\+20|0020)[\s-]?|0)?1[0125](?:[\s-]?\d){8}(?!\d)",
                0.9,
            )],
        ),
        # --- health and insurance ids ---
        PatternRecognizer(
            supported_entity="MRN",
            name="MrnRecognizer",
            patterns=[Pattern(
                "mrn", r"\b(?:MRN|medical record (?:number|no\.?))[\s:#-]*\d{5,12}\b", 0.9)],
        ),
        PatternRecognizer(
            supported_entity="INSURANCE_ID",
            name="InsuranceRecognizer",
            patterns=[
                Pattern("ins_code", r"\b(?:POL|INS|LIC)-?\d{6,12}\b", 0.9),
                Pattern("ins_label",
                        r"\b(?:policy|insurance)(?: (?:number|no\.?))?[\s:#-]*[A-Z0-9]{0,4}-?\d{6,12}[A-Z0-9]*\b",
                        0.85),
            ],
        ),
        # --- labelled ids seen in the training data: "SSN: ...", "Tax Number: ...", "ID: ..." ---
        PatternRecognizer(
            supported_entity="US_SSN",
            name="SsnFormatRecognizer",
            patterns=[Pattern("ssn_format", r"\b\d{3}[-.]\d{2}[-.]\d{4}\b", 0.85)],
        ),
        PatternRecognizer(
            supported_entity="ID_NUMBER",
            name="LabelledIdRecognizer",
            patterns=[Pattern(
                "labelled_id",
                r"\b(?:social security(?: number)?|social number|ssn|tax ?(?:id|num(?:ber)?)s?|tax"
                r"|id card number|national id|id(?: no\.?| number)?|imei|pan|aadhaar|dl"
                r"|driver'?s? licen[cs]e(?: num(?:ber)?| no\.?)?|licen[cs]e(?: num(?:ber)?| no\.?)?"
                r"|passport(?: number| no\.?)?|security pin|pin)\b"
                r"\s*[:#]\s*\*?(?=[A-Z0-9 .\-/]*\d)[A-Z0-9][A-Z0-9.\-/]*(?: [A-Z0-9.\-/]+){0,3}",
                0.85,
            )],
        ),
        PatternRecognizer(
            supported_entity="BANK_ACCOUNT",
            name="AccountNumberRecognizer",
            patterns=[Pattern(
                "account",
                r"\b(?:account|acct|a/c)s?(?: (?:no\.?|number|numbers|#))?\s*[:#]?\s*\d[\d \-]{6,24}\d",
                0.85,
            )],
        ),
        PatternRecognizer(
            supported_entity="DATE_OF_BIRTH",
            name="DateOfBirthRecognizer",
            patterns=[Pattern(
                "dob",
                r"\b(?:date of birth|d\.?o\.?b\.?|born(?: on)?|birth ?date)\s*[:\-,]?\s*"
                r"(?:\d{1,4}[\-/.]\d{1,2}[\-/.]\d{1,4}|\d{1,2}\s+[A-Za-z]+\s+\d{4}"
                r"|[A-Za-z]+\s+\d{1,2},?\s+\d{4}|[A-Za-z]+/\d{2,4})",
                0.85,
            )],
        ),
        PatternRecognizer(
            supported_entity="NATIONAL_ID",
            name="AadhaarFormatRecognizer",
            patterns=[Pattern("aadhaar_format", r"(?<!\d)\d{4}[\s-]\d{4}[\s-]\d{4}(?!\d)", 0.8)],
        ),
        PatternRecognizer(
            supported_entity="PHONE_NUMBER",
            name="IntlPhoneRecognizer",
            patterns=[Pattern(
                "intl_phone",
                r"(?<![\w+])(?:\+\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)",
                0.75,
            )],
        ),
        PatternRecognizer(
            supported_entity="ID_NUMBER",
            name="LongNumberRecognizer",
            # a bare run of 9+ digits (accounts, ids); no false hits on 300 safe test rows
            patterns=[Pattern("long_number", r"(?<![\w.\[$€£₹,-])\d{9,24}(?![\w,\]])(?!\.\d)", 0.6)],
        ),
        # --- HIPAA identifiers with a known shape (v4; zero hits on 1,013 safe rows in val.jsonl) ---
        PatternRecognizer(
            supported_entity="ID_NUMBER",
            name="CodeIdRecognizer",
            # upper-case codes with 4+ digits: BIO-7645298134, CUS748921, AET-7832-1594-67
            patterns=[Pattern(
                "code_id",
                r"(?-i:\b(?=[A-Z0-9-]{7,}\b)(?=(?:[A-Z-]*\d){4})(?=[A-Z0-9-]*[A-Z])"
                r"[A-Z0-9]{2,}(?:-[A-Z0-9]{2,}){0,3}\b)",
                0.6,
            )],
        ),
        PatternRecognizer(
            supported_entity="VEHICLE_ID",
            name="VinRecognizer",
            patterns=[Pattern(
                "vin", r"(?-i:\b(?=[A-HJ-NPR-Z0-9]*\d)(?=[A-HJ-NPR-Z0-9]*[A-Z])[A-HJ-NPR-Z0-9]{17}\b)", 0.85)],
        ),
        PatternRecognizer(
            supported_entity="DEVICE_ID",
            name="DeviceIdRecognizer",
            patterns=[
                Pattern("uuid", r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", 0.85),
                Pattern("mac", r"\b(?:[0-9a-f]{2}[:-]){5}[0-9a-f]{2}\b", 0.85),
                Pattern("hex_id", r"(?-i:\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{16,64}\b)", 0.6),
            ],
        ),
        PatternRecognizer(
            supported_entity="LOCATION",
            name="CoordinateRecognizer",
            patterns=[Pattern(
                "coordinate",
                r"(?:lat(?:itude)?\s*[:=]?\s*)?[-+]?\d{1,2}\.\d{3,}\s*°?\s*[NS]?\s*,\s*"
                r"(?:lon(?:gitude)?\s*[:=]?\s*)?[-+]?\d{1,3}\.\d{3,}\s*°?\s*[EW]?\b",
                0.8,
            )],
        ),
        PatternRecognizer(
            supported_entity="URL",
            name="UrlWithIdRecognizer",
            # only URLs that carry a person's id; public links stay so answers keep working
            patterns=[Pattern(
                "url_with_id",
                r"\b(?:https?|ftp)://\S*[?&](?:\w*id|patient\w*|user\w*|account\w*|email|token|key)=[^\s&#]+\S*",
                0.85,
            )],
        ),
        PatternRecognizer(
            supported_entity="PASSWORD",
            name="CardSecurityRecognizer",
            patterns=[Pattern("cvv", r"\b(?:cvv|cvc|security code)\b\s*[:#]?\s*\d{3,4}\b", 0.85)],
        ),
        # --- secrets and credentials (API keys, tokens, passwords in configs and logs) ---
        PatternRecognizer(
            supported_entity="SECRET",
            name="SecretRecognizer",
            patterns=[
                Pattern("key_value",
                        r"\b\w*(?:api[_-]?key|secret(?:[_-]?key)?|access[_-]?token|auth[_-]?token|token|app[_-]?id)\b"
                        r"[\"']?\s*[:=]\s*[\"']?[^\s\"',;]{8,}[\"']?",
                        0.9),
                Pattern("token_format",
                        r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|(?:sk|pk|rk)_(?:live|test)_[^\s\"',;]{8,}|AKIA[0-9A-Z]{16})",
                        0.95),
                Pattern("jwt", r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b", 0.95),
                Pattern("random_token",
                        r"(?-i:(?<![\w./-])(?=[A-Za-z0-9_.-]*[A-Z])(?=[A-Za-z0-9_.-]*[a-z])(?=[A-Za-z0-9_.-]*\d)"
                        r"[A-Za-z0-9_.-]{24,}(?![\w/-]))",
                        0.7),
                Pattern("cookie",
                        r"\b[\w-]+=[^;\s]+;\s*(?:Path|Domain|Expires|Max-Age|HttpOnly|Secure|SameSite)\b[^\n]*",
                        0.8),
            ],
        ),
        PatternRecognizer(
            supported_entity="PASSWORD",
            name="PasswordRecognizer",
            patterns=[Pattern(
                "password", r"\b\w*(?:password|passwd|pwd)\b[\"']?\s*[:=]\s*[\"']?[^\s\"',;]{4,}[\"']?", 0.9)],
        ),
        # --- offline email (Presidio's own needs the internet) ---
        PatternRecognizer(
            supported_entity="EMAIL_ADDRESS",
            name="OfflineEmailRecognizer",
            patterns=[Pattern("email", r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b", 0.95)],
        ),
    ]


@lru_cache(maxsize=1)
def get_analyzer() -> AnalyzerEngine:
    """Build the analyzer once; loading GLiNER takes a few seconds."""
    nlp = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
    }).create_engine()

    registry = RecognizerRegistry(supported_languages=["en"])
    registry.add_recognizer(GLiNERRecognizer(
        model_name=GLINER_MODEL,
        entity_mapping=GLINER_LABELS,
        flat_ner=False,
        multi_label=True,
        map_location="cpu",
    ))
    # Presidio's rule-based recognizers with checksums (no internet needed)
    for rec in (CreditCardRecognizer(), IbanRecognizer(), IpRecognizer(),
                UsSsnRecognizer(), InAadhaarRecognizer()):
        registry.add_recognizer(rec)
    for rec in _custom_recognizers():
        registry.add_recognizer(rec)

    return AnalyzerEngine(registry=registry, nlp_engine=nlp, supported_languages=["en"])


@dataclass
class PurifyResult:
    text: str                                                # masked text sent to the LLM
    mapping: dict[str, str] = field(default_factory=dict)    # "[PHONE_1]" -> "01012345678"
    entities: list[dict] = field(default_factory=list)       # what was found, for logs and tests


def _drop_overlaps(results):
    """Keep the strongest span when two findings overlap."""
    kept = []
    for r in sorted(results, key=lambda r: (-r.score, -(r.end - r.start))):
        if all(r.end <= k.start or r.start >= k.end for k in kept):
            kept.append(r)
    return sorted(kept, key=lambda r: r.start)


def _looks_like_name(value: str, score: float) -> bool:
    """Drop pronouns, roles and low-confidence 'names' (e.g. disease names)."""
    if score < PERSON_THRESHOLD:
        return False
    if re.search(r"[\d._@]", value):          # user names like soel.genziani or frihi2020
        return True
    words = re.findall(r"[^\W\d_]+", value)
    if not words:
        return False
    if any(not w.isascii() for w in words):    # Arabic and other scripts have no capitals
        return True
    return any(w[0].isupper() and w.lower() not in NOT_A_NAME for w in words)


def _looks_like_credential(value: str, score: float) -> bool:
    """GLiNER also tags plain words (SSH, Redis, none) as secrets; keep real-looking ones."""
    return bool(re.search(r"[\d_@$!%^&*./\-]", value)) or len(value) >= 16 or score >= 0.85


def _keep(entity_type: str, value: str, score: float) -> bool:
    if entity_type == "PERSON":
        return _looks_like_name(value, score)
    if entity_type in CREDENTIAL_TYPES:
        return _looks_like_credential(value, score)
    return True


def purify(text: str, threshold: float = DEFAULT_THRESHOLD) -> PurifyResult:
    found = [r for r in get_analyzer().analyze(text=text, language="en")
             if r.score >= threshold and r.entity_type in PLACEHOLDER
             and _keep(r.entity_type, text[r.start:r.end], r.score)]
    spans = _drop_overlaps(found)

    counters: dict[str, int] = {}
    seen: dict[tuple[str, str], str] = {}        # same value -> same placeholder
    mapping: dict[str, str] = {}
    entities: list[dict] = []
    out, last = [], 0

    for r in spans:
        value = text[r.start:r.end]
        prefix = PLACEHOLDER[r.entity_type]
        key = (prefix, value.lower())
        if key not in seen:
            counters[prefix] = counters.get(prefix, 0) + 1
            seen[key] = f"[{prefix}_{counters[prefix]}]"
            mapping[seen[key]] = value
        out.append(text[last:r.start])
        out.append(seen[key])
        last = r.end
        entities.append({"type": r.entity_type, "value": value, "start": r.start, "end": r.end,
                         "placeholder": seen[key], "score": round(r.score, 2)})
    out.append(text[last:])

    return PurifyResult(text="".join(out), mapping=mapping, entities=entities)


def restore(text: str, mapping: dict[str, str]) -> str:
    """Put real values back, e.g. in tool arguments right before execution."""
    for placeholder, value in mapping.items():
        text = text.replace(placeholder, value)
    return text


def route_input(text: str, classifier_label: str | None = None) -> PurifyResult:
    """Entry point for the input guardrail.

    classifier_label is the class from the DeBERTa classifier (guardrail_inspect in
    the Kaggle notebook). The purifier runs on every message, because the classifier
    can miss PII; the label is kept only for logging until SCRUM-19 wires it in.
    """
    return purify(text)
