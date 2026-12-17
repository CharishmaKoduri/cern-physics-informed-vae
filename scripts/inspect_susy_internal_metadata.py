import json

with open("susy_record.json", encoding="utf-8") as f:
    metadata = json.load(f)["metadata"]

for key in ["_bucket", "_file_indices", "pids"]:
    value = metadata.get(key, "<NOT FOUND>")
    print(f"\n{key}:")
    print("Type:", type(value).__name__)
    print(json.dumps(value, indent=2))
