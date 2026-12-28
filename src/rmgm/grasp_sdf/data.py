"""Matched pose splits and RMF-MT mesh/SDF preprocessing."""

import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import trimesh

from rmgm.grasp.data import sha256, write_json


AUTHOR_GRASP = Path(__file__).resolve().parents[3] / "external/riemannian-meanflow-author/grasp"


def author_imports():
    """Import the pinned author package without rewriting its model or loss."""
    os.environ.setdefault("GEOMSTATS_BACKEND", "pytorch")
    if str(AUTHOR_GRASP) not in sys.path:
        sys.path.insert(0, str(AUTHOR_GRASP))
    from src.data.util import enforce_trimesh, process_mesh_to_sdf
    return enforce_trimesh, process_mesh_to_sdf


def prepare(manifest_path, output, sdf_size=32):
    """Cache author-style SDFs and training-only translation normalization."""
    source = json.loads(Path(manifest_path).read_text())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    enforce_trimesh, process_mesh_to_sdf = author_imports()
    entries = []
    for record in source["objects"]:
        if sha256(record["h5_path"]) != record["h5_sha256"] or sha256(record["mesh_path"]) != record["mesh_sha256"]:
            raise ValueError(f"Raw source changed: {record['object_id']}")
        target = output / (record["object_id"] + ".npz")
        cache_complete = False
        if target.exists():
            with np.load(target) as existing:
                cache_complete = "centroid" in existing.files
        if not cache_complete:
            with h5py.File(record["h5_path"]) as handle:
                transforms = handle["grasps/transforms"][:]
                positive = np.flatnonzero(handle["grasps/qualities/flex/object_in_gripper"][:] == 1)
            mesh = enforce_trimesh(trimesh.load(record["mesh_path"]))
            mesh.apply_scale(record["mesh_scale"])
            sdf, scale, centroid = process_mesh_to_sdf(mesh, sdf_size)
            poses = transforms[positive]
            np.savez_compressed(target, sdf=sdf.astype("float32"), scale=np.float32(scale),
                                rotation=poses[:, :3, :3].astype("float32"),
                                translation=(poses[:, :3, 3] - centroid).astype("float32"),
                                positive_source_indices=positive, centroid=centroid)
        with np.load(target) as cache:
            if len(cache["rotation"]) != record["n_positive"]:
                raise ValueError(f"Positive grasp count changed: {record['object_id']}")
            positive = cache["positive_source_indices"]
            if "pose_splits_source_indices" in record:
                indices = {split: np.searchsorted(positive, record["pose_splits_source_indices"][split]).tolist()
                           for split in ("train", "val", "test")}
            else:
                indices = {split: list(range(len(positive))) if record["split"] == split else []
                           for split in ("train", "val", "test")}
        with np.load(target) as cache:
            centroid = cache["centroid"].tolist()
        entries.append({"id": record["object_id"], "cache": str(target.resolve()),
                        "cache_sha256": sha256(target), "split": record["split"], "indices": indices,
                        "centroid": centroid, "mesh_path": record["mesh_path"],
                        "mesh_scale": record["mesh_scale"], "radius_m": record["radius_m"]})
    train_translations = []
    for entry in entries:
        with np.load(entry["cache"]) as cache:
            train_translations.append(cache["translation"][entry["indices"]["train"]])
    training = np.concatenate([x for x in train_translations if len(x)])
    low, high = training.min(0), training.max(0)
    if np.any(high <= low):
        raise ValueError("Translation normalization has a zero-width axis")
    result = {"schema": 1, "source_manifest": str(Path(manifest_path).resolve()),
              "source_sha256": sha256(manifest_path), "author_sdf_size": sdf_size,
              "translation_min": low.tolist(), "translation_max": high.tolist(),
              "protocol": source["protocol"], "objects": entries}
    write_json(output / "manifest.json", result)
    return result


class SDFData:
    """Small in-memory pilot loader; full-data runs require a bounded cache."""

    def __init__(self, manifest_path, device="cpu"):
        self.manifest = json.loads(Path(manifest_path).read_text())
        self.device = torch.device(device)
        self.objects = []
        low = torch.tensor(self.manifest["translation_min"], device=device, dtype=torch.float32)
        high = torch.tensor(self.manifest["translation_max"], device=device, dtype=torch.float32)
        for entry in self.manifest["objects"]:
            if sha256(entry["cache"]) != entry["cache_sha256"]:
                raise ValueError(f"SDF cache changed: {entry['id']}")
            with np.load(entry["cache"]) as cache:
                p = torch.as_tensor(cache["translation"].copy(), device=device)
                self.objects.append({"id": entry["id"], "r": torch.as_tensor(cache["rotation"].copy(), device=device),
                                     "p": 2 * (p - low) / (high - low) - 1,
                                     "sdf": torch.as_tensor(cache["sdf"].copy(), device=device),
                                     "scale": torch.as_tensor(cache["scale"].copy(), device=device),
                                     "centroid": entry["centroid"], "mesh_path": entry["mesh_path"],
                                     "mesh_scale": entry["mesh_scale"], "radius_m": entry["radius_m"],
                                     "indices": {k: torch.tensor(v, dtype=torch.long, device=device)
                                                 for k, v in entry["indices"].items()}})
        self.train_ids = [i for i, obj in enumerate(self.objects) if len(obj["indices"]["train"])]

    def batch(self, count, rng, split="train"):
        """Draw equal numbers of conditions, then positive poses for each."""
        pool = self.train_ids if split == "train" else [i for i, x in enumerate(self.objects) if len(x["indices"][split])]
        ids = torch.tensor(pool, device=self.device)[torch.randint(len(pool), (count,), generator=rng, device=self.device)]
        rotation = torch.empty(count, 3, 3, device=self.device, dtype=torch.float32)
        translation = torch.empty(count, 3, device=self.device, dtype=torch.float32)
        for i in ids.unique().tolist():
            mask = ids == i
            obj = self.objects[i]
            allowed = obj["indices"][split]
            chosen = allowed[torch.randint(len(allowed), (int(mask.sum()),), generator=rng, device=self.device)]
            rotation[mask], translation[mask] = obj["r"][chosen], obj["p"][chosen]
        sdf = torch.stack([self.objects[i]["sdf"] for i in ids.tolist()])
        scale = torch.stack([self.objects[i]["scale"] for i in ids.tolist()])
        return ids, rotation, translation, sdf, scale
