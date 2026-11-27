"""Build the tissue-tile index that training windows are drawn from, once.

    python scripts/prepare_data.py

Needs MIDOG++ in $KARYO_DATA/MIDOGpp (default data/MIDOGpp): datasets_xvalidation.csv,
databases/MIDOG++.json and images/*.tiff. Writes $KARYO_DATA/derived/tiles320.npz and
uncompressed copies of the LZW-compressed images to $KARYO_DATA/derived/rgb/ (about 4 GB), so
every region can be memory-mapped. Only CSV "train" cases are indexed.
"""

import time

import numpy as np

from karyo.data import midog, tiles


def main():
    for p in (midog.ROOT / "datasets_xvalidation.csv", midog.ROOT / "databases" / "MIDOG++.json"):
        assert p.exists(), f"{p} is missing: see the README for the download"
    cases = midog.load_cases()
    ids = sorted(i for i, c in cases.items() if c["split"] == "train")
    case_ids, corners = [], []
    t0 = time.time()
    for n, i in enumerate(ids, 1):
        tiles.ensure_rgb(i)
        c = tiles.tile_corners(tiles.open_rgb(i))
        case_ids.append(np.full(len(c), i))
        corners.append(c)
        if n % 25 == 0 or n == len(ids):
            print(f"{n}/{len(ids)} cases, {sum(map(len, corners)):,} tiles, {time.time() - t0:.0f} s",
                  flush=True)
    tiles.INDEX.parent.mkdir(parents=True, exist_ok=True)
    np.savez(tiles.INDEX, case_ids=np.concatenate(case_ids), corners=np.concatenate(corners))
    for i in sorted(i for i, c in cases.items() if c["split"] == "test"):
        tiles.ensure_rgb(i)  # test regions are read at evaluation; never indexed for training
    print(f"wrote {tiles.INDEX}")


if __name__ == "__main__":
    main()
