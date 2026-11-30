#!/usr/bin/env python3
"""Standalone zero-dependency CA Voice Agent classifier & guardrailed reply generator."""

import json
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SKILL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATES_PATH = os.path.join(SKILL_DIR, "resources", "templates.json")

with open(TEMPLATES_PATH, "r", encoding="utf-8") as f:
    TEMPLATES = json.load(f)


def classify_intent(text: str) -> str:
    msg = text.lower().strip()
    gst_kw = [
        "gst", "gstr", "notice", "mismatch", "3b", "sales",
        "जीएसटी", "जी एस टी", "जीएसटीआर", "नोटिस", "मिसमैच", "अंतर", "बिक्री", "थ्री बी", "3बी",
    ]
    itr_kw = [
        "itr", "defective", "income tax", "income", "return", "form 16", "form16", "tax return",
        "आईटीआर", "आई टी आर", "डिफेक्टिव", "इनकम टैक्स", "रिटर्न", "फॉर्म 16", "फॉर्म सोलह", "गलत", "अधूरी",
    ]
    human_kw = [
        "ca sir", "ca se", "human", "baat", "call", "agent", "phone", "talk to", "speak to", "callback",
        "सीए", "सी ए", "सर से", "बात", "कॉल", "फोन", "अकाउंटेंट",
    ]
    filing_kw = [
        "filing", "status", "pending", "pan", "document", "docs", "hui kya", "hua kya", "check", "filed",
        "फाइलिंग", "स्टेटस", "पेंडिंग", "हुई क्या", "हुआ क्या", "दस्तावेज", "दस्तावेज़", "पैन", "चेक",
    ]
    if any(k in msg for k in gst_kw):
        return "GST_NOTICE"
    if any(k in msg for k in itr_kw):
        return "ITR_DEFECTIVE"
    if any(k in msg for k in human_kw):
        return "HUMAN_REQUEST"
    if any(k in msg for k in filing_kw):
        return "FILING_STATUS"
    return "UNCLEAR"


def handle_message(user_message: str) -> dict:
    intent = classify_intent(user_message)
    tpl = TEMPLATES.get(intent, TEMPLATES["UNCLEAR"])
    docs = tpl.get("docs_needed", [])
    if not docs:
        response = tpl["plain_hindi"]
    else:
        response = f"{tpl['plain_hindi']} आपको ये दस्तावेज़ चाहिए: {', '.join(docs)}। {tpl['next_step']}"
    return {
        "intent": intent,
        "user_message": user_message,
        "response": response,
        "docs_needed": docs,
        "next_step": tpl.get("next_step", ""),
    }


def self_test() -> int:
    cases = [
        ("मुझे जीएसटी नोटिस आया है", "GST_NOTICE"),
        ("Mera ITR defective ho gaya hai", "ITR_DEFECTIVE"),
        ("मेरी फाइलिंग का स्टेटस बताइए", "FILING_STATUS"),
        ("CA sir se baat karni hai", "HUMAN_REQUEST"),
        ("hello weather today", "UNCLEAR"),
    ]
    for msg, expected in cases:
        res = handle_message(msg)
        assert res["intent"] == expected, f"Expected {expected}, got {res['intent']} for {msg!r}"
    print(f"[OK] All {len(cases)} self-test cases passed.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Usage: python classify_and_reply.py \"<client message>\" | --self-test")
        sys.exit(0)
    if sys.argv[1] == "--self-test":
        sys.exit(self_test())
    query = " ".join(sys.argv[1:])
    print(json.dumps(handle_message(query), ensure_ascii=False, indent=2))
