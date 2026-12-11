"""Kaggle CPU validation of all registered dataset bytes and native task recipes."""
import hashlib
import json
from pathlib import Path
import subprocess
import time
from urllib.request import urlopen

from paper_recipe import command


def fingerprint(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=90) as reply:
                return hashlib.file_digest(reply, "sha256").hexdigest()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(3 * (attempt + 1))


def main():
    protocol = json.loads(Path("protocol.json").read_bytes())
    repo = Path("/kaggle/temp/gfp-recipes")
    subprocess.run(["git", "clone", "--quiet", "--no-checkout", protocol["upstream"], str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", "--quiet", "--detach", protocol["revision"]], check=True)
    base = f"https://huggingface.co/datasets/{protocol['dataset_repository']}/resolve/{protocol['dataset_revision']}/"
    records = []
    for name in protocol["datasets"]:
        row = {"dataset": name}
        for file, key in (("metadata.json", "metadata_sha256"), ("main_data.hdf5", "corpus_sha256")):
            got = fingerprint(base + name.split("/", 1)[1] + "/data/" + file)
            if got != protocol[key][name]:
                raise ValueError(f"Unexpected {file} hash for {name}")
            row[key] = got
        row["recipes"] = {arm: {seed: command(repo, name, arm, seed)[2:] for seed in protocol["seeds"]}
                          for arm in protocol["arms"]}
        records.append(row)
        print(name, "data, metadata, 16 native configurations verified", flush=True)
    Path("/kaggle/working/panel-preflight.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
