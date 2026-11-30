# Compliance Flows & Intent Taxonomy

The CA Voice Agent separates **intent understanding** from **tax-law explanation** so the LLM can never hallucinate tax rules, section numbers, or legal advice.

## Supported Intents

| Intent | Trigger Signals (Hindi / Hinglish / English) | Required Documents |
| --- | --- | --- |
| `GST_NOTICE` | `gst`, `gstr`, `notice`, `mismatch`, `3b`, `sales`, `जीएसटी`, `जीएसटीआर`, `नोटिस`, `मिसमैच`, `अंतर`, `बिक्री` | नोटिस की पीडीएफ, उस महीने का जीएसटीआर-1, उस महीने का जीएसटीआर-3बी |
| `ITR_DEFECTIVE` | `itr`, `defective`, `income tax`, `return`, `form 16`, `आईटीआर`, `डिफेक्टिव`, `इनकम टैक्स`, `रिटर्न`, `फॉर्म 16` | आईटीआर एक्नॉलेजमेंट, फॉर्म 16, बैंक स्टेटमेंट |
| `FILING_STATUS` | `filing`, `status`, `pending`, `pan`, `hui kya`, `फाइलिंग`, `स्टेटस`, `पेंडिंग`, `हुई क्या`, `पैन` | पैन नंबर के आखिरी 4 अंक |
| `HUMAN_REQUEST` | `ca sir`, `ca se`, `human`, `baat`, `call`, `agent`, `सीए`, `सर से`, `बात`, `कॉल`, `फोन` | None (routes callback to CA) |
| `UNCLEAR` | Unrelated, noisy STT, or ambiguous input | None (politely asks to clarify) |

## Response Rendering Formula

- If `docs_needed` is empty (`HUMAN_REQUEST`, `UNCLEAR`):
  `response = template["plain_hindi"]`
- Otherwise:
  `response = f"{template['plain_hindi']} आपको ये दस्तावेज़ चाहिए: {', '.join(template['docs_needed'])}। {template['next_step']}"`

## Structured Ticket Output

Every handled call produces a structured ticket for the CA firm's back-office queue:

```json
{
  "intent": "GST_NOTICE",
  "user_message": "मुझे जीएसटी नोटिस आया है",
  "response": "...",
  "docs_needed": ["नोटिस की पीडीएफ", "उस महीने का जीएसटीआर-1", "उस महीने का जीएसटीआर-3बी"],
  "next_step": "कृपया नोटिस की तारीख नोट करें और सीए सर को भेज दें।"
}
```
