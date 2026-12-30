import csv, glob, json, os
src = max(glob.glob("runs/*/checkpoints/graph/triples.json"), key=os.path.getmtime)
rows = {(c["ticker"], p.get("action_type"), t["predicate"], t["object"]["name"], p.get("quote"))
        for c in json.load(open(src)) for t in c["triples"] for p in [t["properties"]] if p.get("role") == "action"}
csv.writer(open("actions.csv", "w", newline="")).writerows(sorted(rows, key=str))
print(src, len(rows), "actions -> actions.csv")
