import json

with open("susy_record.json", encoding="utf-8") as f:
    data = json.load(f)

metadata = data["metadata"]

for section in ("files", "distribution"):
    value = metadata.get(section)

    print("\n" + "=" * 70)
    print(section.upper())
    print("=" * 70)

    if isinstance(value, list):
        print("Entries:", len(value))
        for item in value[:3]:
            print(json.dumps(item, indent=2))
    elif isinstance(value, dict):
        print(json.dumps(value, indent=2))
    else:
        print(value)
