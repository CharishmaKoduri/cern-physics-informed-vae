import json

with open("susy_record.json", encoding="utf-8") as f:
    data = json.load(f)

def walk(obj, path=""):
    if isinstance(obj, dict):
        for key, value in obj.items():
            current = f"{path}.{key}" if path else key
            if any(term in key.lower() for term in (
                "cross", "xsec", "gridpack", "weight",
                "filter", "efficiency", "lhe"
            )):
                print(f"{current}: {value}")
            walk(value, current)
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            walk(value, f"{path}[{i}]")

walk(data)
