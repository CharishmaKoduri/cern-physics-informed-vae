import json
from pathlib import Path

terms = ("cross", "section", "xsec", "filter", "efficiency",
         "process", "generator", "weight", "luminosity")

for filename in ("qcd_semantics.json", "susy_semantics.json"):
    print("\n" + "=" * 75)
    print("FILE:", filename)
    print("=" * 75)

    data = json.loads(Path(filename).read_text(encoding="utf-8"))
    print("TOP-LEVEL KEYS:", list(data.keys()))

    def inspect(obj, path=""):
        if isinstance(obj, dict):
            for key, value in obj.items():
                current = f"{path}.{key}" if path else key
                if any(term in key.lower() for term in terms):
                    print(f"\n{current}:")
                    print(str(value)[:1800])
                inspect(value, current)
        elif isinstance(obj, list):
            for i, value in enumerate(obj[:30]):
                inspect(value, f"{path}[{i}]")

    inspect(data)
