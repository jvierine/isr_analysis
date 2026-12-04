"""Reduce a Space-Track gp_history window to one element set per object.

    python nearest_epoch.py history.json REF_ISO_UTC out.tle

Keeps, for every NORAD id, the element set whose epoch is closest to the
reference time, and writes three-line elements (name line prefixed '0 ').
"""
import json
import sys
from datetime import datetime, timezone

src, ref, dst = sys.argv[1], sys.argv[2], sys.argv[3]
t0 = datetime.fromisoformat(ref).replace(tzinfo=timezone.utc).timestamp()
best = {}
for r in json.load(open(src)):
    if not (r.get("TLE_LINE1") and r.get("TLE_LINE2")):
        continue
    e = datetime.fromisoformat(r["EPOCH"]).replace(tzinfo=timezone.utc).timestamp()
    k = r["NORAD_CAT_ID"]
    if k not in best or abs(e - t0) < best[k][0]:
        best[k] = (abs(e - t0), r)
with open(dst, "w") as o:
    for _, r in sorted(best.values(), key=lambda x: int(x[1]["NORAD_CAT_ID"])):
        o.write(f"0 {r.get('OBJECT_NAME') or ''}\n{r['TLE_LINE1']}\n{r['TLE_LINE2']}\n")
ages = sorted(v[0] / 3600 for v in best.values())
print(f"{len(best)} objects; median |epoch - ref| {ages[len(ages)//2]:.1f} h, 90% {ages[int(.9*len(ages))]:.1f} h")
