import re


PRIVATE_REFERENCE_PATTERNS = (
    ("private network address",
     r"\b(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}\b(?!-\d)"),
    ("station serial number", r"\b[A-Z]{3}\d[A-Z]\d{6}\b"),
    ("personal home directory", r"/(?:home|Users)/[^/\s\"']+"),
    ("session workspace", r"\b(?:agent|session)[-_]workspace\b"),
    ("SSH login", r"\b(?:ssh|scp|rsync)\s+[a-z_][\w.-]*@[a-z0-9][\w.-]*"),
)

_MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|November|December|"
    "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
)
MEASUREMENT_DATE_PATTERN = (
    r"(?i:\b(?:20\d{2}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[/-]\d{1,2}[/-]20\d{2}|"
    r"\d{1,2}\s+[a-z]+\s+20\d{2})(?:T\d{2}:\d{2}(?::\d{2})?)?\b)"
    rf"|(?i:\b\d{{1,2}}(?:[\u2013-]\d{{1,2}})?\s+(?:{_MONTHS})\b)"
    rf"|(?i:\b(?:{_MONTHS})\s+(?:\d{{1,2}}|20\d{{2}})\b|\bJST\b)"
)
OPERATIONAL_EVIDENCE_FIELDS = {
    "started", "utc", "started_utc", "finished_utc", "timestamp",
    "sample_start_unix", "sample_end_unix", "pk", "pipeline_pk",
    "pipeline_uuid", "record_uuid", "unique_id", "run", "encoder_messages",
}


def assert_no_private_references(test, text, name):
    for description, pattern in PRIVATE_REFERENCE_PATTERNS:
        if re.search(pattern, text):
            test.fail(f"{name} contains a {description}")


def assert_public_evidence(test, value, name):
    if isinstance(value, dict):
        for key, child in value.items():
            test.assertNotIn(key, OPERATIONAL_EVIDENCE_FIELDS, f"{name}: operational field {key}")
            test.assertFalse(key.endswith(("_unix", "_utc", "_timestamp")), f"{name}: clock field {key}")
            if key == "pipeline":
                test.assertIsInstance(child, dict, f"{name}: runtime pipeline identifier")
            if key == "t":
                test.assertIsInstance(child, (int, float), f"{name}: t must be elapsed seconds")
                test.assertGreaterEqual(child, 0, name)
                test.assertLess(child, 1_000_000_000, f"{name}: t must not be a Unix timestamp")
            assert_public_evidence(test, key, name)
            assert_public_evidence(test, child, name)
    elif isinstance(value, list):
        for child in value:
            assert_public_evidence(test, child, name)
    elif isinstance(value, (int, float)):
        test.assertFalse(1_000_000_000 <= value < 10_000_000_000
                         or 1_000_000_000_000 <= value < 10_000_000_000_000,
                         f"{name}: bare Unix timestamp")
    elif isinstance(value, str):
        assert_no_private_references(test, value, name)
        test.assertNotRegex(value, MEASUREMENT_DATE_PATTERN, name)
        test.assertNotRegex(value, r"\b[0-9A-HJKMNP-TV-Z]{26}(?:_\d+)?\b", name)
        test.assertNotRegex(value, r"\[PID \d+", name)
