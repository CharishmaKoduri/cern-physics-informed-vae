import json
from pathlib import Path

for filename in ("qcd_record.json", "susy_record.json"):
    data = json.loads(Path(filename).read_text(encoding="utf-8"))

    print("\n" + "=" * 70)
    print(filename)
    print("=" * 70)

    steps = data.get("metadata", {}).get("methodology", {}).get("steps", [])

    for i, step in enumerate(steps):
        for config in step.get("configuration_files", []):
            if config.get("process") == "GEN":
                print("STEP:", i)
                print(json.dumps(config, indent=2))
