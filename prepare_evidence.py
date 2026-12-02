import pymupdf
import json
import csv
import hashlib
import unicodedata

from pathlib import Path
from collections import Counter
from bisect import bisect_right
from datetime import date

DATA = Path("data")
PROC = DATA / "processed"

config = json.loads(
    Path("config.json").read_text(encoding="utf-8")
)

regions = [
    "Andaman and Nicobar Islands", "Andhra Pradesh",
    "Arunachal Pradesh", "Assam", "Bihar",
    "Chhattisgarh", "Goa", "Gujarat", "Haryana and Delhi",
    "Himachal Pradesh", "Jammu and Kashmir", "Jharkhand",
    "Karnataka", "Kerala", "Ladakh", "Lakshadweep",
    "Madhya Pradesh", "Maharashtra", "Manipur",
    "Meghalaya", "Mizoram", "Nagaland", "Odisha",
    "Punjab", "Rajasthan", "Sikkim",
    "Tamil Nadu and Puducherry", "Telangana", "Tripura",
    "Uttar Pradesh", "Uttarakhand", "West Bengal"
]

en_starts = [
    1, 5, 19, 24, 32, 39, 46, 49, 61, 68, 83, 104,
    110, 120, 125, 131, 133, 139, 162, 168, 172, 178,
    187, 191, 209, 233, 237, 243, 250, 253, 264, 280
]

regional_starts = [
    1, 5, 20, 23, 31, 37, 44, 47, 64, 71, 86, 108,
    113, 125, 132, 136, 138, 144, 150, 153, 157, 162,
    169, 174, 193, 210, 213, 225, 237, 241, 254, 264
]

region_lang = {
    "Bihar": "hi",
    "Chhattisgarh": "hi",
    "Haryana and Delhi": "hi",
    "Himachal Pradesh": "hi",
    "Jharkhand": "hi",
    "Madhya Pradesh": "hi",
    "Rajasthan": "hi",
    "Uttar Pradesh": "hi",
    "Uttarakhand": "hi",
    "Maharashtra": "mr",
    "West Bengal": "bn",
    "Tripura": "bn",
    "Tamil Nadu and Puducherry": "ta",
    "Andhra Pradesh": "te",
    "Telangana": "te"
}

script_ranges = {
    "hi": (0x0900, 0x097F),
    "mr": (0x0900, 0x097F),
    "bn": (0x0980, 0x09FF),
    "ta": (0x0B80, 0x0BFF),
    "te": (0x0C00, 0x0C7F)
}


def script_ratio(text, lang):
    low, high = script_ranges[lang]

    letters = [
        c for c in text
        if unicodedata.category(c)[0] in ("L", "M")
    ]

    return sum(
        low <= ord(c) <= high for c in letters
    ) / max(len(letters), 1)


def clean_text(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "")
    text = text.replace("ϐ", "f")
    return " ".join(text.split())


passages = []
seen = set()
counts = Counter()
skipped = Counter()

with (DATA / "sources.csv").open(encoding="utf-8-sig") as f:
    sources = list(csv.DictReader(f))

for source in sources:

    doc_id = source["doc_id"]

    if doc_id not in [
        "icar_kharif_en", "icar_kharif_regional"
    ]:
        continue

    path = DATA / "raw" / f"{doc_id}.pdf"
    doc = pymupdf.open(path)

    is_english = doc_id == "icar_kharif_en"

    expected_pages = 310 if is_english else 294
    offset = 16 if is_english else 15
    starts = en_starts if is_english else regional_starts
    end = 293 if is_english else 277

    print(doc_id, "PDF pages:", len(doc))

    if len(doc) != expected_pages:
        raise RuntimeError(
            "Unexpected PDF layout. Check page numbering."
        )

    sha = hashlib.sha256(path.read_bytes()).hexdigest()

    for i, page in enumerate(doc):

        printed_page = i + 1 - offset

        if printed_page < 1 or printed_page >= end:
            continue

        region = regions[
            bisect_right(starts, printed_page) - 1
        ]

        lang = "en" if is_english else region_lang.get(region)

        if lang is None:
            skipped["outside_language_scope"] += 1
            continue

        text = clean_text(page.get_text("text", sort=True))

        if lang != "en" and script_ratio(text, lang) < 0.4:
            skipped[f"{lang}_encoding_issue"] += 1
            continue

        words = text.split()
        size = config["chunk_words"]
        step = size - config["overlap_words"]

        for start in range(0, len(words), step):

            chunk = " ".join(words[start:start + size])

            if len(chunk) < 150:
                continue

            if lang != "en" and script_ratio(chunk, lang) < 0.4:
                continue

            key = (region, chunk.casefold())

            if key in seen:
                continue

            seen.add(key)

            passages.append({
                **source,
                "language": lang,
                "region": region,
                "split_group": f"icar_2025:{region}",
                "url": source["url"].replace(
                    "https://icar.gov.in/",
                    "https://icar.org.in/"
                ),
                "passage_id": f"{doc_id}:p{i+1}:w{start}",
                "page": i + 1,
                "printed_page": printed_page,
                "text": chunk,
                "retrieved_on": str(date.today()),
                "source_sha256": sha
            })

            counts[lang] += 1

            if start + size >= len(words):
                break

    doc.close()


if not passages:
    raise RuntimeError("No usable passages collected.")

output = PROC / "passages_clean_candidate.jsonl"

with output.open("w", encoding="utf-8") as f:
    for row in passages:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print("\nTotal candidate passages:", len(passages))
print("\nLanguage distribution:")
print(dict(counts))

print("\nSkipped pages:")
print(dict(skipped))

print("\nSample passages:")

for lang in config["languages"]:
    sample = next(
        (p for p in passages if p["language"] == lang),
        None
    )

    if sample:
        print(lang, ":", sample["text"][:250])

print("\nSaved to:", output)