"""
merge_words.py

Swaps re-extracted words into your main dataset file and writes a NEW,
sorted file. Your original file is never modified.

For every homograph that appears in the new extraction (e.g. plant, club,
chair, date), all of its old rows are removed from the main file and
replaced by the new rows. Every other word is left exactly as it was.

Press Run in your editor after setting the paths below.
"""

import json
import os
from collections import Counter

# ---------------------------------------------------------------------------
# SETTINGS — edit these
# ---------------------------------------------------------------------------
MAIN_FILE = "/Users/jackweinstein/Downloads/SeniorThesis/Latent-Diffusion-Thesis/data_generation/dataset_raw/[DATASET]_candidates.jsonl"   # your current ~8,000-row dataset
NEW_FILE = "/Users/jackweinstein/Downloads/SeniorThesis/Latent-Diffusion-Thesis/data_generation/[FIX]_candidates.jsonl"            # output of the 4-word re-run
OUT_FILE = "/Users/jackweinstein/Downloads/SeniorThesis/Latent-Diffusion-Thesis/data_generation/Dataset_v2.jsonl" # new merged file (original kept)
MIN_PER_SENSE = 20                            # just for the warning at the end

os.chdir(os.path.dirname(os.path.abspath(__file__)))


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


main_rows = read_jsonl(MAIN_FILE)
new_rows = read_jsonl(NEW_FILE)

# Which words are being replaced: whatever appears in the new extraction.
replaced = sorted({r["homograph"] for r in new_rows})
print(f"Replacing {len(replaced)} words: {', '.join(replaced)}")

# Keep every old row except those for the replaced words.
kept = [r for r in main_rows if r["homograph"] not in replaced]
dropped = len(main_rows) - len(kept)

# Make new rows carry the same fields as the main file (missing ones -> null),
# so every row in the merged file has the same set of keys.
fields = list(main_rows[0].keys())
for f in new_rows[0].keys():
    if f not in fields:
        fields.append(f)


def conform(r):
    return {f: r.get(f) for f in fields}


# Drop any new sentence that already exists elsewhere in the file.
seen_texts = {r["text"].lower() for r in kept}
added = []
for r in new_rows:
    key = r["text"].lower()
    if key not in seen_texts:
        seen_texts.add(key)
        added.append(conform(r))

merged = [conform(r) for r in kept] + added

# Sort: by homograph, then sense, then source article, then text.
merged.sort(key=lambda r: (r["homograph"], r["sense_id"],
                           r.get("article_title") or "", r["text"]))

# If the file uses ids, give the replaced words fresh sequential ids.
if "id" in fields:
    counters = Counter()
    for r in merged:
        if r["homograph"] in replaced:
            counters[r["homograph"]] += 1
            r["id"] = f"{r['homograph']}_nat_{counters[r['homograph']]:04d}"

with open(OUT_FILE, "w") as f:
    for r in merged:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

# Report.
print(f"Removed {dropped} old rows, added {len(added)} new rows "
      f"({len(new_rows) - len(added)} duplicates skipped).")
print(f"Wrote {len(merged)} rows to {OUT_FILE} (original untouched).\n")
counts = Counter((r["homograph"], r["sense_id"]) for r in merged)
for word in replaced:
    senses = {s: n for (w, s), n in counts.items() if w == word}
    flag = "" if min(senses.values()) >= MIN_PER_SENSE else "   <- still under minimum"
    print(f"  {word:8s} {senses}{flag}")