import json

with open("susy_record.json", encoding="utf-8") as f:
    data = json.load(f)

print("LINKS:")
for key, value in data.get("links", {}).items():
    print(f"\n{key}:")
    print(value)

print("\nMETADATA KEYS:")
for key in data.get("metadata", {}):
    print("-", key)
