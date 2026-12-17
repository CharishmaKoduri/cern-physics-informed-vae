import json

with open("susy_record.json", encoding="utf-8") as f:
    data = json.load(f)

print("TOP-LEVEL KEYS:")
for key in data:
    print("-", key)

print("\nFILES-RELATED STRUCTURE:")
for key, value in data.items():
    if "file" in key.lower() or "distribution" in key.lower():
        print(f"\n{key}:")
        if isinstance(value, dict):
            print("Nested keys:", list(value.keys()))
        elif isinstance(value, list):
            print("Number of entries:", len(value))
            print("First entry:", value[0] if value else "Empty")
        else:
            print(value)
