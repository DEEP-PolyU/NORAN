"""Convert official Stanford ogbl-biokg and ogbl-wikikg2 ZIPs to NORAN inputs.

Only run on verified official archives. The .pt files include large arrays of
entity negatives. They are read but not exported for relation prediction.
"""
import argparse
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile

import numpy as np
from numpy._core.multiarray import _reconstruct
import torch


def read_pt(file):
    # Both original .pt formats use legacy NumPy pickles. Keep the restricted
    # PyTorch loader and scope the NumPy array allowlist to this official input.
    array_support = [
        (_reconstruct, "numpy.core.multiarray._reconstruct"),
        _reconstruct, np.ndarray, np.dtype,
        type(np.dtype("int32")), type(np.dtype("int64")),
    ]
    with torch.serialization.safe_globals(array_support):
        return torch.load(file, map_location="cpu", weights_only=True)


def write_triples(data, output, typed):
    columns = ["head", "relation", "tail"]
    if typed:
        columns += ["head_type", "tail_type"]
    n = len(data["head"])
    if not n or any(len(data[key]) != n for key in columns):
        raise ValueError(f"Bad OGB split, expected equal length columns {columns}")
    head, rel, tail = (np.asarray(data[key]).reshape(n) for key in columns[:3])
    with output.open("x", encoding="utf-8") as file:
        for i in range(n):
            h, r, t = int(head[i]), int(rel[i]), int(tail[i])
            if typed:
                h = f"{data['head_type'][i]}:{h}"
                t = f"{data['tail_type'][i]}:{t}"
            file.write(f"{h}\t{r}\t{t}\n")
    return n


def convert(archive, directory):
    if directory.exists():
        raise FileExistsError(f"Choose a new destination directory: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as source, tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        target = Path(tmp) / "data"
        target.mkdir()
        roots = ["biokg/split/random", "wikikg-v2/split/time"]
        root = next((r for r in roots if f"{r}/train.pt" in source.namelist()), None)
        if root is None:
            raise ValueError("Expected the Stanford OGB biokg.zip or wikikg-v2.zip archive")
        for split in ("train", "valid", "test"):
            pt = Path(tmp) / "split.pt"
            with source.open(f"{root}/{split}.pt") as src, pt.open("wb") as file:
                shutil.copyfileobj(src, file, 1024 * 1024)
            count = write_triples(read_pt(pt), target / f"{split}.txt", root.startswith("biokg"))
            print(f"{split}: {count:,} triples", flush=True)
        target.rename(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("directory", type=Path, help="new output directory")
    args = parser.parse_args()
    convert(args.archive, args.directory)

