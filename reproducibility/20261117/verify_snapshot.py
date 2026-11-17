"""Verify the published source and numerical-record inventory without estimation."""

import hashlib
import json
from pathlib import Path


def verify(root):
    inventory = json.loads((root / "MANIFEST.json").read_text())
    for name, expected in inventory["files"].items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Unsafe path: {name}")
        content = (root / path).read_bytes()
        if len(content) != expected["bytes"] or hashlib.sha256(content).hexdigest() != expected["sha256"]:
            raise ValueError(f"Checksum mismatch: {name}")
    records = list((root / "records/followup/mixture_benchmark/records").glob("*.json"))
    if len(records) != 210:
        raise ValueError(f"Expected 210 attempt records, found {len(records)}")
    for path in records:
        value = json.loads(path.read_text())
        if set(value) != {"result"} or not set(value["result"]) <= {"status", "converged", "eligible"}:
            raise ValueError(f"Not a status-only derivative: {path.name}")
    print(f"Verified {len(inventory['files'])} files and all 210 external-attempt status records.")


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent)
