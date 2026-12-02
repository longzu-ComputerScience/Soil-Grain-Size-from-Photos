"""Build the two small UCL inputs used by ``build_b2_manifest.py``.

UCL data: Gong & Burningham, iPhone 14 Pro photos of coastal sediment with sieve
mass bins, Zenodo record 21805039 (CC BY 4.0). In B2 they are used only to
*evaluate* (UCL-dev); they never enter training.

  zip-manifest  read only the ZIP central directory of SamplePhotos_ID_zoomlevel.zip
                with HTTP Range requests (about 70 KB instead of the 406 MB archive)
  bins          convert sheet ``sample_%`` of Gong_DebenData.xlsx to per-sample mass bins

    python scripts/build_ucl_inputs.py zip-manifest --out runs/ucl_zip_manifest.json
    python scripts/build_ucl_inputs.py bins --xlsx Gong_DebenData.xlsx --out runs/ucl_bins.json
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

ZIP_URL = "https://zenodo.org/api/records/21805039/files/SamplePhotos_ID_zoomlevel.zip/content"
EOCD = struct.Struct("<IHHHHIIH")
CENTRAL = struct.Struct("<IHHHHHHIIIHHHHHII")
BIN_LABELS = ["<4", "4-8", "8-16", "16-31", "31-63", "63-125", "125-250", "250-500", "500-1000",
              "1000-2000", "2000-4000", "4000-8000", "8000-16000", "16000-32000", ">32000"]


def parse_central_directory(data: bytes, n: int) -> list[dict]:
    pos, files = 0, []
    for _ in range(n):
        fields = CENTRAL.unpack_from(data, pos)
        if fields[0] != 0x02014B50:
            raise ValueError("ZIP central header not found")
        flag, compressed, uncompressed = fields[3], fields[8], fields[9]
        name_len, extra_len, comment_len = fields[10:13]
        begin = pos + CENTRAL.size
        name = data[begin:begin + name_len].decode("utf-8" if flag & 0x800 else "cp437")
        files.append({"name": name, "compressed_bytes": compressed, "uncompressed_bytes": uncompressed,
                      "compression_method": fields[4], "crc32": fields[7], "local_header_offset": fields[16],
                      "is_dir": name.endswith("/")})
        pos = begin + name_len + extra_len + comment_len
    return files


def zip_manifest(url: str = ZIP_URL) -> dict:
    import requests

    def get(session, rng):
        r = session.get(url, headers={"Range": rng}, timeout=(10, 60))
        r.raise_for_status()
        if r.status_code != 206:
            raise ValueError("server ignored Range; aborting to avoid a full download")
        return r.content

    with requests.Session() as s:
        tail = get(s, "bytes=-65557")
        at = tail.rfind(b"PK\x05\x06")
        if at < 0:
            raise ValueError("ZIP end-of-central-directory record not found")
        e = EOCD.unpack_from(tail, at)
        count, size, offset = e[4], e[5], e[6]
        directory = get(s, f"bytes={offset}-{offset + size - 1}")
    return {"source_url": url, "file_count": count, "all_entries": parse_central_directory(directory, count)}


def mass_bins(xlsx: Path) -> dict:
    from openpyxl import load_workbook

    ws = load_workbook(xlsx, read_only=True, data_only=True)["sample_%"]
    rows = list(ws.iter_rows(values_only=True))
    if list(rows[1][1:16]) != BIN_LABELS:
        raise ValueError("unexpected bin header in sheet sample_%")
    samples = []
    for row in rows[3:]:
        if not row or row[0] is None:
            continue
        samples.append({"sample_id": int(row[0]), "percentage": [float(v or 0) for v in row[1:16]]})
    return {"source": "https://zenodo.org/records/21805039", "worksheet": "sample_%", "bin_units": "microns",
            "bin_labels": BIN_LABELS, "samples": samples}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build UCL inputs for the B2 manifest.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    z = sub.add_parser("zip-manifest")
    z.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("bins")
    b.add_argument("--xlsx", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    data = zip_manifest() if a.cmd == "zip-manifest" else mass_bins(a.xlsx)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
