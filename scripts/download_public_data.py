#!/usr/bin/env python3
"""
Download the public fatigue-crack-growth benchmark used for calibration.

Dataset : Multi-partner benchmark experiment of fatigue crack growth measurements
          (GDR 3651 FATACRACK), stainless steel and aluminium alloy
Source  : https://doi.org/10.5281/zenodo.3891441   (licence CC-BY 4.0, please cite it)
Contents: crack path, stress-intensity-factor range and crack growth rate

    python scripts/download_public_data.py
"""
import hashlib
import os
import urllib.request
import zipfile

URL = "https://zenodo.org/records/3891441/files/data.zip?download=1"
MD5 = "475901fa1a580a84881c644ff4c35d0f"
DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "public", "fatacrack")


def main():
    os.makedirs(DEST, exist_ok=True)
    zpath = os.path.join(DEST, "data.zip")
    print("downloading", URL)
    urllib.request.urlretrieve(URL, zpath)
    md5 = hashlib.md5(open(zpath, "rb").read()).hexdigest()
    print("md5", md5, "(ok)" if md5 == MD5 else f"(expected {MD5}: file may have changed)")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(DEST)
        names = z.namelist()
    print(f"extracted {len(names)} files to {os.path.abspath(DEST)}:")
    for n in names[:40]:
        print("  ", n)
    print("\nNext: open a file, note the dK and da/dN column names and units, then run\n"
          "  python scripts/calibrate_from_data.py <file> --dk-col <name> --dadn-col <name> "
          "--dk-unit 'MPa.sqrt(m)' --dadn-unit 'm/cycle' --material 'stainless steel'")


if __name__ == "__main__":
    main()
