"""Convert Waddah Ali's delivery orders into K-Means points."""

import argparse
import csv
import io
import math
import re
import zipfile
from contextlib import ExitStack
from pathlib import Path


def open_member(stack, source, name):
    if source.is_dir():
        matches = list(source.rglob(name))
        if len(matches) != 1:
            raise ValueError(f"Expected one {name} under {source}, found {len(matches)}.")
        return stack.enter_context(matches[0].open(encoding="utf-8-sig", newline=""))
    archive = stack.enter_context(zipfile.ZipFile(source))
    matches = [entry for entry in archive.namelist() if Path(entry).name == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one {name} in {source}.")
    return stack.enter_context(io.TextIOWrapper(archive.open(matches[0]), encoding="utf-8-sig", newline=""))


def delivery(rows):
    fields = {re.sub("[^a-z]", "", col.lower()): col for col in rows.fieldnames}
    def coordinate(axis):
        options = ["customer" + suffix for suffix in axis]
        for option in options:
            if option in fields:
                return fields[option]
        raise ValueError(f"Customer coordinate column missing. Columns: {rows.fieldnames}")
    lat, lon = coordinate(["latitude","lat"]), coordinate(["longitude","lon","lng","long"])
    for index, row in enumerate(rows, 2):
        latitude, longitude = float(row[lat]), float(row[lon])
        if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
            raise ValueError(f"Invalid customer coordinates in row {index}.")
        # Equirectangular coordinates in kilometres, referenced to 30 N, 31 E.
        yield (6371.0088 * math.radians(longitude-31) * math.cos(math.radians(30)),
               6371.0088 * math.radians(latitude-30))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Downloaded ZIP or directory of extracted CSV files")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists. Choose a new output path.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        rows = csv.DictReader(open_member(stack, args.source, "talabat_enhanced_orders.csv"))
        points = list(delivery(rows))
        with args.output.open("x", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["east_km", "north_km"])
            writer.writerows(points)
        print(f"Wrote {len(points):,} customer locations.")


if __name__ == "__main__":
    main()
