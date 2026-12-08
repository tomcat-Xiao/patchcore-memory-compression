import json
import os
import re

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
PAT = re.compile(r"^g4_(v_[a-z_]+|random|coreset)_r(010|001)_s42$")
rows = {}
for name in sorted(os.listdir(OUT)):
    match = PAT.match(name)
    if not match:
        continue
    path = os.path.join(OUT, name, "summary.json")
    if not os.path.exists(path):
        print("MISSING", name)
        continue
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    mean = payload.get("mean", {})
    rows[(match.group(2), match.group(1))] = (
        mean.get("image_auroc"), mean.get("pixel_auroc"), mean.get("pro"))

print("ratio variant            image    pixel    pro")
for key in sorted(rows, key=lambda k: (k[0], k[1])):
    ratio, variant = key
    value = rows[key]
    print("%s %-18s %.4f   %.4f   %.4f" % (ratio, variant, value[0], value[1], value[2]))
print("count", len(rows))
