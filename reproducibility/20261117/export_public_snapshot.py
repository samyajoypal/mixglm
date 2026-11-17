"""Export an allowlisted, aggregate-only reproducibility snapshot; never fit models."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile


SOURCE_ARCHIVE_SHA256 = "98773513f9d4721fa148fc1fd14dde38d067751de6eaa97313f833c5906bd30e"
PRODUCTION_EXCLUSIONS = {
    "experiments/revision/submit_revision_suite.sh",
    "tests/test_revision_suite_orchestration_20261026.py",
}
AGGREGATES = (
    "data/production/production_summary_20261112.json",
    "data/production/analysis_20261112.json",
    "data/followup/cached_audit_v3.json",
    "data/followup/full_louis_validation.json",
)
ANALYSIS = (
    "experiments/paper_figures/make_completed_revision_figures.py",
    "experiments/revision/make_reference_report.py",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def public_record(name, value):
    if name.endswith("homogeneous_comparisons_v3.json"):
        value.pop("simulations", None)
        return "Removed unused replication-level simulations list; retained aggregate summaries."
    if name.endswith("flexmix_review_native.json"):
        for entry in value["native_references"]:
            for field in ("data_npz", "train_csv", "rlib"):
                entry["chosen_request"].pop(field, None)
        return "Removed local data and runtime paths from chosen requests."
    if name == "data/production/manifest.json":
        for source in value["sources"].values():
            source["path"] = "inputs/" + Path(source["path"]).name
        for tasks in value["tasks"].values():
            for task in tasks:
                if "raw_path" in task:
                    task["raw_path"] = "inputs/" + Path(task["raw_path"]).name
        value["preflight_tests"]["full_local_suite"]["command"][0] = "python"
        return "Generalized local source, task-input, and interpreter paths; protocol and seeds unchanged."
    raise ValueError(f"Unrecognized public derivative: {name}")


def export(archive_path, output, analysis_root):
    archive_hash = digest(archive_path.read_bytes())
    if archive_hash != SOURCE_ARCHIVE_SHA256:
        raise ValueError("Unreviewed archive: a new source requires a fresh publication-safety audit")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite snapshot: {output}")
    output.mkdir(parents=True)
    inventory = {
        "version": "20261117",
        "scope": "Aggregate-result regeneration with frozen scientific source provenance",
        "source_archive_sha256": archive_hash,
        "excluded": ["Individual-level inputs, predictions, responsibilities, and checkpoints",
                     "Manuscript files and original external data", *sorted(PRODUCTION_EXCLUSIONS)],
        "files": {},
    }
    with zipfile.ZipFile(archive_path) as archive:
        original = json.loads(archive.read("MANIFEST.json"))

        def read(name):
            data = archive.read(name)
            if digest(data) != original["files"][name]["sha256"]:
                raise ValueError(f"Original checksum mismatch: {name}")
            return data

        def add(name, data, source_hash, transformation):
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or "\\" in name:
                raise ValueError(name)
            if name in inventory["files"]:
                raise ValueError(f"Duplicate path: {name}")
            target = output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            inventory["files"][name] = {
                "bytes": len(data), "sha256": digest(data),
                "source_sha256": source_hash, "transformation": transformation,
            }

        production_manifest = json.loads(read("data/production/manifest.json"))
        for name in sorted(original["files"]):
            if name.startswith("code/production/"):
                relative = name.removeprefix("code/production/")
                if relative in PRODUCTION_EXCLUSIONS:
                    continue
                content = read(name)
                if digest(content) != production_manifest["code"][relative]:
                    raise ValueError(f"Source differs from original production manifest: {relative}")
                add(name, content, digest(content), "Unchanged frozen production source.")
        for name in AGGREGATES:
            content = read(name)
            add(name.replace("data/", "records/", 1), content, digest(content), "Unchanged aggregate results.")
        for name in ("data/production/manifest.json",
                     "data/followup/homogeneous_comparisons_v3.json",
                     "data/followup/flexmix_review_native.json"):
            content = read(name)
            value = json.loads(content)
            transformation = public_record(name, value)
            add(name.replace("data/", "records/", 1), encode(value), digest(content), transformation)
        records = sorted(n for n in original["files"] if n.startswith("data/followup/mixture_benchmark/records/"))
        if len(records) != 210:
            raise ValueError(f"Expected 210 external attempts, found {len(records)}")
        for name in records:
            content = read(name)
            result = json.loads(content)["result"]
            projected = {"result": {key: result[key] for key in ("status", "converged", "eligible") if key in result}}
            add(name.replace("data/", "records/", 1), encode(projected), digest(content),
                "Status-only derivative; no fitted arrays, requests, or individual records.")
        for name in ANALYSIS:
            content = (analysis_root / name).read_bytes()
            add("code/analysis/" + name, content, digest(content), "Analysis source for this public snapshot.")
        content = Path(__file__).read_bytes()
        add("export_public_snapshot.py", content, digest(content), "Allowlist and public-derivative construction.")
        for name in ("verify_snapshot.py", "README.txt"):
            content = (analysis_root / "experiments/revision/public_snapshot" / name).read_bytes()
            add(name, content, digest(content), "Public reproduction instructions and integrity checks.")
        inventory["production_source_files"] = sum(n.startswith("code/production/") for n in inventory["files"])
        inventory["original_production_source_files"] = original["production_source_files_verified"]
    (output / "MANIFEST.json").write_bytes(encode(inventory))
    return inventory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--analysis-root", type=Path, required=True)
    args = parser.parse_args()
    result = export(args.archive, args.out, args.analysis_root)
    print(f"Wrote {len(result['files'])} allowlisted files to {args.out}")
