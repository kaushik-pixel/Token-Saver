"""Check the privacy layer on made-up records: python test_redaction.py"""
import redact_layer

# The number is how many personal details were planted in each record.
RECORDS = [
    ("Email priya@example.com or call +91 98765 43210.", 2),
    ("Card 4111 1111 1111 1111 was charged on 2026-12-25.", 1),
    ("Aadhaar 1234 5678 9012 and PAN ABCDE1234F are on file.", 2),
    ("Write to a.rao@mail.example.org and a.rao@mail.example.org again.", 1),
    ("The gift was 5,000 on 12/03/2026, invoice 20261225.", 0),
    ("Office line (020) 7946 0958, mobile 9876543210.", 2),
]

planted = caught = 0
for text, expected in RECORDS:
    table = {}
    masked = redact_layer.mask(text, table, names=False)
    planted += expected
    caught += min(len(table), expected)
    flag = "ok " if len(table) == expected else "CHECK"
    print(f"{flag} {len(table)}/{expected}  {masked}")
    assert redact_layer.restore(masked, table) == text, "restore did not give the original back"

print(f"caught {caught} of {planted} planted details; every record restored exactly")
