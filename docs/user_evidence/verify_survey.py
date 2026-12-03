"""Verify screenshot-derived aggregate counts; no model inference or private data."""
import csv
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent
def read(name):
    with (root / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

ratings = read("listening_rating_counts.csv")
assert len(ratings) == 24
assert len({(r["maqam"],r["prompt"],r["sample"],r["criterion"]) for r in ratings}) == 24
summary = defaultdict(lambda: [0, 0, 0])
for r in ratings:
    counts = [int(r[f"rating_{i}_count"]) for i in range(1, 6)]
    assert min(counts) >= 0
    n = sum(counts)
    total = sum(i*c for i,c in enumerate(counts, 1))
    assert n == int(r["n_ratings"]) == 2
    assert abs(total/n-float(r["mean_rating"])) < 1e-9
    s = summary[r["criterion"]]
    s[0] += total; s[1] += n; s[2] += sum(counts[3:])
expected = {"Maqam authenticity": [59,12,12], "Melodic coherence": [50,12,12], "Continuity with the input melody": [50,12,11], "Rhythmic naturalness": [48,12,9]}
assert dict(summary) == expected
for c,(total,n,high) in summary.items():
    print(f"{c}: {total}/{n} = {total/n:.2f}/5; {high}/{n} ratings 4 or 5")
for r in read("preference_counts.csv"):
    counts = [int(r[k]) for k in ["A","B","C","no_clear_preference"]]
    assert sum(counts) == int(r["n_respondents"]) == 2
    assert counts == {"Rast":[0,1,1,0],"Bayati":[0,0,2,0]}[r["maqam"]]
    print(r["maqam"], "preference:", counts)
u = {r["response"]:int(r["count"]) for r in read("usefulness_counts.csv")}
assert sum(u.values()) == 2 and u["Usable with minor editing"] == 2
print("Usefulness: 2/2 usable with minor editing; independent respondents n=2")
print("PASS: aggregate arithmetic verified. Audio identities and original response records not verified.")
