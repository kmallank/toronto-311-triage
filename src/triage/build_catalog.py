"""Build data/catalog.json from Toronto's "311 Service Requests - Customer Initiated" CSVs.

Usage:  python -m triage.build_catalog [--top 60]

Reads every data/raw/SR*.csv (one file per year), counts requests per
Service Request Type, keeps the top N *problem* types, and writes the catalogue.
Descriptions/examples already in catalog.json are preserved, so re-running
never wipes text you've reviewed.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

from triage.catalog import CatalogEntry, load_catalog, save_catalog
from triage.config import CATALOG_PATH, RAW_DIR

# The City's CSVs don't quote this division name, so its comma splits the row.
DIVISIONS_WITH_COMMAS = ["Environment, Climate & Forestry"]

# Same request, two codes in use at once. Map the alias onto the main label.
ALIASES = {
    "Amplified or Musical Instrument Noise": "Amplified Sound or Instrument Sound",
}

# High-volume types that are transactions, not problems to triage
# (a resident asking for a bigger bin isn't reporting an issue).
EXCLUDED = {
    "Publication Request - Solid Waste",
    "Residential: Garbage Bin: Exchange to Small",
    "Residential: Garbage Bin: Exchange to Medium",
    "Residential: Garbage Bin: Exchange to Large",
    "Residential: Garbage Bin: Exchange to Extra Large",
    "Residential: Recycle Bin: Exchange to Large",
    "Residential: Recycle Bin: Exchange to Extra Large",
    "Residential: Recycle Bin: Additional Extra Large",
    "Additional Residential Organic Bin",
    "Request Water Service Turn Off",
    "Request Water Service Turn On",
    "Bin Investigation Request",  # internal follow-up code, not something residents describe
}


def parse_row(row: list[str]) -> tuple[str, str, str]:
    """Return (request_type, division, section) from one raw CSV row.

    Columns: Creation Date, Status, Postal(3), Street 1, Street 2, Ward,
             Service Request Type, Division, Section
    The first 7 never contain commas; the tail can, because the file isn't
    properly quoted. We reassemble Division/Section from what's left.
    """
    request_type = row[6].strip()
    tail = row[7:]
    for div in DIVISIONS_WITH_COMMAS:
        n = div.count(",") + 1
        if ",".join(tail[:n]) == div:
            return request_type, div, ",".join(tail[n:]).strip()
    return request_type, tail[0].strip(), ",".join(tail[1:]).strip()


def count_types(csv_paths: list[Path]) -> tuple[Counter, dict[str, tuple[str, str]]]:
    counts: Counter = Counter()
    where: dict[str, tuple[str, str]] = {}   # request_type -> (division, section)
    for path in csv_paths:
        # The City exports these as Windows-1252, not UTF-8 (accents in street names).
        with open(path, newline="", encoding="cp1252") as f:
            reader = csv.reader(f)
            next(reader)  # header
            for row in reader:
                if len(row) < 9:
                    continue
                rtype, division, section = parse_row(row)
                rtype = ALIASES.get(rtype, rtype)
                counts[rtype] += 1
                where.setdefault(rtype, (division, section))
    return counts, where


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top", type=int, default=60)
    args = parser.parse_args()

    csv_paths = sorted(RAW_DIR.glob("SR*.csv"))
    if not csv_paths:
        raise SystemExit(
            f"No CSVs in {RAW_DIR}. Download a yearly ZIP (e.g. sr2025.zip) from "
            "https://open.toronto.ca/dataset/311-service-requests-customer-initiated/ "
            "and unzip it there."
        )
    print(f"Reading {[p.name for p in csv_paths]}")
    counts, where = count_types(csv_paths)
    n_years = len(csv_paths)

    existing = {e.request_type: e for e in load_catalog()} if CATALOG_PATH.exists() else {}

    entries = []
    for rtype, total in counts.most_common():
        if rtype in EXCLUDED:
            continue
        division, section = where[rtype]
        entry = CatalogEntry(
            request_type=rtype,
            division=division,
            section=section,
            yearly_volume=round(total / n_years),
        )
        if rtype in existing:  # keep descriptions/examples/review flags
            old = existing[rtype]
            entry.description, entry.examples = old.description, old.examples
            entry.generated, entry.reviewed = old.generated, old.reviewed
        entries.append(entry)
        if len(entries) == args.top:
            break

    save_catalog(entries)
    missing = sum(1 for e in entries if not e.description)
    print(f"{len(counts)} types in data -> kept top {len(entries)} -> {CATALOG_PATH}")
    print(f"{missing} entries still need a description/examples.")


if __name__ == "__main__":
    main()
