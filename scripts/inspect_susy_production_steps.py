import json

with open("susy_record.json", encoding="utf-8") as f:
    metadata = json.load(f)["metadata"]

steps = metadata.get("methodology", {}).get("steps", [])

print("NUMBER OF PRODUCTION STEPS:", len(steps))

for i, step in enumerate(steps):
    print("\n" + "=" * 70)
    print("STEP", i)
    print("=" * 70)
    print("Keys:", list(step.keys()))
    print(json.dumps(step, indent=2))
