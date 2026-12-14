"""Acquire only official, version-pinned AutoDock Vina Windows assets."""
import json
from pathlib import Path
import urllib.request
import sys

from bindra.manuscript.artifacts import write_json, sha256, timestamp


def main():
    directory = Path("tools/docking");directory.mkdir(parents=True, exist_ok=True)
    url = "https://api.github.com/repos/ccsb-scripps/AutoDock-Vina/releases/tags/v1.2.7"
    request = urllib.request.Request(url, headers={"User-Agent": "BINDRA-manuscript-reproducibility"})
    with urllib.request.urlopen(request, timeout=60) as response:
        release = json.load(response)
    candidates = [a for a in release["assets"] if "win" in a["name"].lower() and a["name"].endswith(".exe") and "split" not in a["name"].lower()]
    if len(candidates) != 1:
        raise ValueError("ambiguous official Windows Vina asset: "+str([a["name"] for a in candidates]))
    asset = candidates[0];destination = directory/asset["name"]
    if not destination.exists():
        with urllib.request.urlopen(asset["browser_download_url"], timeout=120) as response:
            data = response.read()
        if len(data) != asset["size"]:
            raise ValueError("Vina download byte count mismatch")
        temporary=destination.with_suffix(".download");temporary.write_bytes(data);temporary.replace(destination)
    sys.path.insert(0, str((directory/"python_packages").resolve()))
    from importlib.metadata import version
    packages={name:version(name) for name in ("meeko", "posebusters", "gemmi")}
    write_json(directory/"assets.json", {"source":url,"release":"v1.2.7","tag_commit":release["target_commitish"],
        "vina_path":str(destination.resolve()),"vina_sha256":sha256(destination),"asset_url":asset["browser_download_url"],
        "packages":packages,"package_directory":str((directory/"python_packages").resolve()),"acquired_at":timestamp()})
    (directory/"requirements.lock").write_text("\n".join(f"{name}=={value}" for name,value in packages.items())+"\n")
    print(json.dumps({"vina":str(destination),"packages":packages}))


if __name__=="__main__":main()
