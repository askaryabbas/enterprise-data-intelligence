import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
source = ROOT / "data/raw/documents.json"
destination = ROOT / "data/raw/documents.jsonl"

with source.open("r", encoding="utf-8") as file:
    records = json.load(file)

with destination.open("w", encoding="utf-8") as file:
    for record in records:
        line = json.dumps(record, ensure_ascii=False)
        file.write(line + "\n")

print(f"Converted {len(records)} records")
print(f"Output: {destination}")
