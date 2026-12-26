"""Detect an instruction-tuned translator refusing, apologising, or annotating instead of translating.

A refusal is fluent Urdu (or English) of ordinary length in the right script, so every structural
check in `urdu_text.caption_checks` passes it (docs/FINDINGS.md Finding 2). What a refusal has
that a caption translation never has is a first-person speaker and policy vocabulary. The
patterns below are deliberately broad; `scripts/16_flag_refusals.py` writes the matches to a TSV
for a human to confirm, because a few captions say these things legitimately
("No one can turn down a pizza pie").
"""
from __future__ import annotations

import re

# (reason, pattern). Urdu patterns are matched on the raw string; English ones case-insensitively.
_PATTERNS: list[tuple[str, re.Pattern]] = [(r, re.compile(p, re.I)) for r, p in [
    # first-person inability / apology
    ("ur_cannot",      r"میں\s+.{0,60}?نہیں\s+کر\s+سکت[اےی]"),
    ("ur_cannot2",     r"(ترجمہ|وضاحت)\s+(نہیں|نہ)\s+(کر|ہو)\s+سک"),
    ("ur_apology",     r"(معافی|معذرت)\s+(چاہتا|چاہتی|خواہ)"),
    ("ur_sorry",       r"\bافسوس\b.{0,30}(نہیں|نہ)"),
    # clarification requests: "could you please...", "I did not understand", "is not clear"
    ("ur_clarify",     r"کیا\s+آپ\s+(براہ\s*کرم|مہربانی)|سمجھ\s+نہیں\s+(پایا|پائی|سکا|سکی|پا\s+رہ)|واضح\s+نہیں\s+ہے|دوبارہ\s+(بیان|لکھ)"),
    # policy vocabulary
    ("ur_policy",      r"(نامناسب|نا\s*مناسب|فحش|غیر\s*اخلاقی|نفرت\s*(انگیز|پر\s*مبنی)|جنسی\s+مواد|قابل\s+اعتراض|توہین\s*آمیز)"),
    ("ur_as_model",    r"(زبان\s+ماڈل|اے\s*آئی\s+(ماڈل|اسسٹنٹ)|مصنوعی\s+ذہانت)"),
    # translator's notes
    ("ur_note",        r"(نوٹ|براہ\s+کرم\s+نوٹ|وضاحت)\s*[:：]"),
    ("ur_typo",        r"(ٹائپو|املا\s+کی\s+غلطی|غلط\s+املا)"),
    # English refusals and notes that slipped through as the "translation"
    ("en_cannot",      r"\bI\s+(cannot|can't|am\s+unable\s+to|won't|will\s+not|am\s+not\s+able\s+to)\b"),
    ("en_sorry",       r"\bI('m|\s+am)\s+sorry\b|\bapologi[sz]e\b"),
    ("en_as_model",    r"\bas\s+an?\s+(AI|large\s+language\s+model|language\s+model)\b|\bI\s+am\s+programmed\b"),
    ("en_policy",      r"\b(inappropriate|explicit|offensive|hateful|hate\s+speech|sexual(ly)?|obscene|unethical|harmful|vulgar)\b"),
    ("en_note",        r"\b(please\s+note|note\s*:|the\s+(caption|text|sentence)\s+(appears|seems)\s+to\s+(be|contain))\b"),
    ("en_typo",        r"\b(typo|misspell(ed|ing)|appears\s+to\s+be\s+a\s+typo)\b"),
    ("en_request",     r"\b(could\s+you\s+(please\s+)?(provide|clarify)|please\s+provide)\b"),
    # meta-commentary: the model talks about the request instead of translating it
    ("en_meta",        r"\b(I\s+will\s+(assume|translate)|you\s+are\s+right|my\s+apologies|as\s+per\s+the\s+instructions|"
                       r"this\s+(is|appears\s+to\s+be)\s+an?\s+(nonsensical|incomplete|difficult|grammatically)|"
                       r"text-based\s+AI|under\s+development)\b"),
    # a parenthetical English aside is never part of an Urdu caption
    ("en_paren",       r"^\s*\([A-Za-z]"),
]]


def refusal_reasons(text: str) -> list[str]:
    """Pattern names that fire on `text`; empty when it looks like a translation."""
    return [name for name, pat in _PATTERNS if pat.search(text or "")]


def is_refusal(text: str) -> bool:
    return bool(refusal_reasons(text))
