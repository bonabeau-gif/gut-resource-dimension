#!/usr/bin/env python3
"""Verify SHA-256 checksums of all retained source/data files, without network access."""
from pathlib import Path
import hashlib
ROOT=Path(__file__).resolve().parents[1]
MAN=ROOT/'MANIFEST.sha256'

def main():
    count=0
    for line in MAN.read_text().splitlines():
        if not line.strip():continue
        sha,name=line.split('  ',1)
        file=ROOT/name
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest()!=sha:
            raise AssertionError(f'Missing or altered package file: {name}')
        count+=1
    print(f'PASS: {count} source/data checksum entries')

if __name__=='__main__':main()
