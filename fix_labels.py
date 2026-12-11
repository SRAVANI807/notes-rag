import json
from pathlib import Path

OFFSET = 23
p = Path("eval/golden_set.json")
data = json.loads(p.read_text(encoding="utf-8"))

for q in data:
    for r in q["relevant"]:
        r["pages"] = [x + OFFSET for x in r["pages"]]

p.write_text(json.dumps(data, indent=2), encoding="utf-8")
print("shifted", len(data), "questions by", OFFSET)