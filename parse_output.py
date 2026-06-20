import csv
with open('output.csv', 'r') as f:
    reader = csv.DictReader(f)
    rows = list(reader)

supported = sum(1 for r in rows if r['claim_status'] == 'supported')
contradicted = sum(1 for r in rows if r['claim_status'] == 'contradicted')
nei = sum(1 for r in rows if r['claim_status'] == 'not_enough_information')

fallbacks = [r for r in rows if "Reasoning provider failed after retries" in r['evidence_standard_met_reason'] or "System error during processing" in r['evidence_standard_met_reason']]
print(f"Total rows: {len(rows)}")
print(f"Supported: {supported}")
print(f"Contradicted: {contradicted}")
print(f"Not Enough Information: {nei}")
print(f"Fallback Rows: {len(fallbacks)}")
for r in fallbacks:
    print(f"  - {r['user_id']}: {r['evidence_standard_met_reason']}")
