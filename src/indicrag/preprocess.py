"""Complete ICAR PDF preprocessing, cleaning, validation, and leakage/review-queue generation."""
import csv
import hashlib
import json
import re
import shutil
import unicodedata
from bisect import bisect_right
from collections import Counter
from datetime import date
from pathlib import Path

import pymupdf

from .common import C, DATA, PROC, dump, normalize, uid, write_jsonl

REGIONS = [
    "Andaman and Nicobar Islands", "Andhra Pradesh",
    "Arunachal Pradesh", "Assam", "Bihar",
    "Chhattisgarh", "Goa", "Gujarat", "Haryana and Delhi",
    "Himachal Pradesh", "Jammu and Kashmir", "Jharkhand",
    "Karnataka", "Kerala", "Ladakh", "Lakshadweep",
    "Madhya Pradesh", "Maharashtra", "Manipur",
    "Meghalaya", "Mizoram", "Nagaland", "Odisha",
    "Punjab", "Rajasthan", "Sikkim",
    "Tamil Nadu and Puducherry", "Telangana", "Tripura",
    "Uttar Pradesh", "Uttarakhand", "West Bengal",
]

EN_STARTS = [
    1, 5, 19, 24, 32, 39, 46, 49, 61, 68, 83, 104,
    110, 120, 125, 131, 133, 139, 162, 168, 172, 178,
    187, 191, 209, 233, 237, 243, 250, 253, 264, 280,
]

REGIONAL_STARTS = [
    1, 5, 20, 23, 31, 37, 44, 47, 64, 71, 86, 108,
    113, 125, 132, 136, 138, 144, 150, 153, 157, 162,
    169, 174, 193, 210, 213, 225, 237, 241, 254, 264,
]

REGION_LANG = {
    "Bihar": "hi", "Chhattisgarh": "hi", "Haryana and Delhi": "hi",
    "Himachal Pradesh": "hi", "Jharkhand": "hi", "Madhya Pradesh": "hi",
    "Rajasthan": "hi", "Uttar Pradesh": "hi", "Uttarakhand": "hi",
    "Maharashtra": "mr", "West Bengal": "bn", "Tripura": "bn",
    "Tamil Nadu and Puducherry": "ta", "Andhra Pradesh": "te", "Telangana": "te",
}

SCRIPT_RANGES = {
    "hi": (0x0900, 0x097F), "mr": (0x0900, 0x097F),
    "bn": (0x0980, 0x09FF), "ta": (0x0B80, 0x0BFF), "te": (0x0C00, 0x0C7F),
}

TESS_LANG = {"en": "eng", "hi": "hin", "mr": "mar", "bn": "ben", "ta": "tam", "te": "tel"}
UNIT_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:kg|g|mg|ml|l|ha|acre|cm|mm|m|%|days?|weeks?|months?|°c|q/ha|t/ha)\b", re.I)


def script_ratio(text: str, lang: str) -> float:
    if lang == "en":
        letters = [c for c in text if unicodedata.category(c)[0] == "L"]
        return sum(ord(c) < 128 for c in letters) / max(len(letters), 1)
    low, high = SCRIPT_RANGES[lang]
    letters = [c for c in text if unicodedata.category(c)[0] in ("L", "M")]
    return sum(low <= ord(c) <= high for c in letters) / max(len(letters), 1)


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "").replace("ϐ", "f").replace("\ufffd", "")
    # Remove standalone page number lines or repetitive header artifacts
    lines = []
    for ln in text.splitlines():
        s = " ".join(ln.split())
        if not s or re.fullmatch(r"\d{1,4}", s):
            continue
        lines.append(s)
    return " ".join(lines)


def extract_page_text(page, lang: str, tessdata_dir: Path) -> tuple[str, str]:
    # Clip top/bottom 5% margins to exclude decorative headers/footers
    rect = page.rect
    clip = pymupdf.Rect(rect.x0, rect.y0 + rect.height * 0.05, rect.x1, rect.y1 - rect.height * 0.05)
    text = clean_text(page.get_text("text", clip=clip, sort=True))
    method = "pymupdf"
    if lang != "en" and script_ratio(text, lang) < 0.4 and tessdata_dir.exists():
        try:
            tp = page.get_textpage_ocr(language=f"{TESS_LANG[lang]}+eng", dpi=300, full=True, tessdata=str(tessdata_dir))
            ocr_text = clean_text(page.get_text("text", textpage=tp, clip=clip, sort=True))
            if script_ratio(ocr_text, lang) > script_ratio(text, lang):
                text = ocr_text
                method = "pymupdf_tesseract_ocr"
        except Exception:
            pass
    return text, method


def is_unreliable_passage(chunk: str, lang: str) -> tuple[bool, str]:
    if lang != "en" and script_ratio(chunk, lang) < 0.4:
        return True, "low_script_ratio"
    # Check for excessive non-alphanumeric/symbol noise
    alpha_num = sum(unicodedata.category(c)[0] in ("L", "M", "N") for c in chunk)
    if alpha_num / max(len(chunk), 1) < 0.45:
        return True, "excessive_symbols_or_noise"
    # Flag uncertain/corrupted numerical values or pesticide dosages (e.g. broken decimals or stray symbols next to units)
    if re.search(r"(?:\d+\s*[^\w\s.,/%-]+\s*(?:kg|g|ml|l|ha|ppm)|(?:kg|g|ml|l)/ha\s*\?\?)", chunk, re.I):
        return True, "uncertain_dosage_or_unit"
    return False, ""


def preprocess_icar() -> dict:
    tessdata_dir = Path(__file__).resolve().parents[2].resolve() / "tessdata"
    with (DATA / "sources.csv").open(encoding="utf-8-sig") as f:
        sources = {s["doc_id"]: s for s in csv.DictReader(f)}

    passages, review_queue = [], []
    seen = set()
    counts = Counter()
    skipped = Counter()
    methods_used = Counter()
    leakage_dups = 0

    for doc_id in ["icar_kharif_en", "icar_kharif_regional"]:
        if doc_id not in sources:
            continue
        source = sources[doc_id]
        path = DATA / "raw" / f"{doc_id}.pdf"
        if not path.exists():
            raise FileNotFoundError(f"Missing raw PDF: {path}")
        doc = pymupdf.open(path)
        is_english = doc_id == "icar_kharif_en"
        expected_pages = 310 if is_english else 294
        offset = 16 if is_english else 15
        starts = EN_STARTS if is_english else REGIONAL_STARTS
        end = 293 if is_english else 277
        if len(doc) != expected_pages:
            raise RuntimeError(f"{doc_id}: expected {expected_pages} pages, got {len(doc)}")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()

        for i, page in enumerate(doc):
            printed_page = i + 1 - offset
            if printed_page < 1 or printed_page >= end:
                continue
            region = REGIONS[bisect_right(starts, printed_page) - 1]
            lang = "en" if is_english else REGION_LANG.get(region)
            if lang is None:
                skipped["outside_language_scope"] += 1
                continue

            text, ext_method = extract_page_text(page, lang, tessdata_dir)
            methods_used[ext_method] += 1
            ratio = script_ratio(text, lang)
            if lang != "en" and ratio < 0.4:
                skipped[f"{lang}_encoding_issue"] += 1
                review_queue.append({"doc_id": doc_id, "url": source["url"], "page": i + 1, "printed_page": printed_page, "region": region, "language": lang, "reason": "low_script_ratio_after_ocr", "script_ratio": round(ratio, 3), "text_preview": text[:300]})
                continue

            words = text.split()
            size, step = C["chunk_words"], C["chunk_words"] - C["overlap_words"]
            for start in range(0, len(words), step):
                chunk = " ".join(words[start:start + size])
                if len(chunk) < 150:
                    skipped["too_short"] += 1
                    continue
                unreliable, reason = is_unreliable_passage(chunk, lang)
                if unreliable:
                    skipped[f"quarantined_{reason}"] += 1
                    review_queue.append({"doc_id": doc_id, "url": source["url"], "page": i + 1, "printed_page": printed_page, "region": region, "language": lang, "reason": reason, "script_ratio": round(script_ratio(chunk, lang), 3), "text_preview": chunk[:300]})
                    continue
                c_ratio = script_ratio(chunk, lang)
                key = uid(normalize(chunk))
                if key in seen:
                    leakage_dups += 1
                    continue
                seen.add(key)
                has_units = bool(UNIT_RE.search(chunk))
                passages.append({
                    **source,
                    "language": lang,
                    "region": region,
                    "split_group": f"icar_2025:{region}",
                    "passage_id": f"{doc_id}:p{i+1}:w{start}",
                    "page": i + 1,
                    "printed_page": printed_page,
                    "text": chunk,
                    "has_quantitative_units": has_units,
                    "script_ratio": round(c_ratio, 3),
                    "extraction_method": ext_method,
                    "retrieved_on": str(date.today()),
                    "source_sha256": sha,
                })
                counts[lang] += 1
                if start + size >= len(words):
                    break
        doc.close()

    if not passages:
        raise RuntimeError("No usable passages collected during preprocessing.")
    write_jsonl(PROC / "passages.jsonl", passages)
    write_jsonl(PROC / "passage_review_queue.jsonl", review_queue)
    report = {
        "total_passages": len(passages),
        "language_distribution": dict(counts),
        "skipped": dict(skipped),
        "extraction_methods": dict(methods_used),
        "duplicates_removed": leakage_dups,
        "review_queue_count": len(review_queue),
        "tessdata_dir": str(tessdata_dir),
    }
    dump(PROC / "preprocessing_report.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(preprocess_icar(), indent=2))
