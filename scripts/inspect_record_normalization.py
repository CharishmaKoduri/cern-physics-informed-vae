import json
from pathlib import Path

terms = ("cross", "section", "xsec", "filter", "efficiency",
         "luminosity", "generator", "process", "event_count")

for filename in ("qcd_record.json", "susy_record.json"):
    print("\n" + "=" * 70)
    print(filename)
    print("=" * 70)

    data = json.loads(Path(filename).read_text(encoding="utf-8"))

    def search(obj, path=""):
        if isinstance(obj, dict):
            for key, value in obj.items():
                current = f"{path}.{key}" if path else key
                if any(term in key.lower() for term in terms):
                    print(f"\n{current}:")
                    print(str(value)[:2500])
                search(value, current)
        elif isinstance(obj, list):
            for i, value in enumerate(obj):
                search(value, f"{path}[{i}]")

    search(data)
