"""Render matched six-panel object/grasp proposal grids from SDF checkpoints."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
import numpy as np
import torch

from rmgm.grasp.data import load_mesh, sha256, write_json
from rmgm.grasp_sdf.data import SDFData
from rmgm.grasp_sdf.models import make_mgm_model
from rmgm.grasp_sdf.train import native_model, sample


PANELS = (("reference", 0, "ACRONYM positive grasps"),
          ("mgm", 1, "R-MGM"),
          ("mgm_ot_exact", 1, "R-MGM · exact OT"),
          ("rmf_mt_native", 1, "RMF-MT"),
          ("rfm", 1, "RFM · 1 step"),
          ("rfm", 50, "RFM · 50 steps"))

METHOD_TITLES = {"mgm": "R-MGM", "mgm_ot_exact": "R-MGM · exact OT",
                 "mgm_matched_prior": "R-MGM · matched prior",
                 "mgm_ot_sinkhorn": "R-MGM · Sinkhorn OT",
                 "rmf_mt_native": "RMF-MT", "rfm": "RFM"}


@dataclass(frozen=True)
class GraspStyle:
    """Visual controls kept separate from checkpoint sampling."""

    object_color: str = "#1049ff"
    grasp_color: str = "#00cc00"
    background_color: str = "#ffffff"
    object_alpha: float = 0.88
    grasp_alpha: float = 0.9
    grasp_width: float = 1.3
    occluded_alpha: float = 0.22
    elevation: float = 23.0
    azimuth: float = -58.0
    view_scale: float = 1.1


def gripper_segments():
    """Open Franka parallel-jaw outline in the ACRONYM grasp frame, metres."""
    return np.asarray([
        [[0, 0, 0], [0, 0, 0.066]],
        [[-0.041, 0, 0.066], [0.041, 0, 0.066]],
        [[-0.041, 0, 0.066], [-0.041, 0, 0.11217]],
        [[0.041, 0, 0.066], [0.041, 0, 0.11217]],
    ], dtype=np.float64)


def transform_segments(rotations, translations):
    """Apply object-frame SE(3) proposals to the gripper outline."""
    local = gripper_segments()
    return np.einsum("nij,skj->nski", rotations, local) + translations[:, None, None, :]


def split_by_visibility(mesh, segments, elevation, azimuth, subdivisions=8):
    """Classify short gripper pieces by mesh occlusion from the fixed camera."""
    az, el = np.deg2rad([azimuth, elevation])
    toward_camera = np.array([np.cos(el) * np.cos(az),
                              np.cos(el) * np.sin(az), np.sin(el)])
    starts = segments[:, 0]
    ends = segments[:, 1]
    fractions = np.linspace(0, 1, subdivisions + 1)
    points = starts[:, None] * (1 - fractions)[None, :, None] + ends[:, None] * fractions[None, :, None]
    pieces = np.stack((points[:, :-1], points[:, 1:]), axis=2)
    midpoints = pieces.mean(axis=2)
    origins = midpoints + 1e-5 * toward_camera
    rays = np.broadcast_to(toward_camera, origins.shape)
    hidden = mesh.ray.intersects_any(origins.reshape(-1, 3), rays.reshape(-1, 3))
    flat = pieces.reshape(-1, 2, 3)
    return flat[~hidden], flat[hidden]


def load_panel(checkpoint, manifest_path, sdf, scale, steps, seed, device, state=None):
    """Sample a saved method with a fixed random stream and verify its data."""
    if state is None:
        state = torch.load(checkpoint, map_location=device, weights_only=False)
    if state["manifest_sha256"] != sha256(manifest_path):
        raise ValueError(f"Checkpoint uses another prepared dataset: {checkpoint}")
    method = state["method"]
    model = (make_mgm_model(method, state["config"]["width"]) if method.startswith("mgm") else
             native_model(state["config"]["width"], state["config"]["batch"]))
    model.load_state_dict(state["model"])
    model.to(device).eval()
    if method == "rmf_mt_native":
        model.double()
    dtype = next(model.parameters()).dtype
    rng = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        rotations, translations = sample(method, model, sdf.to(dtype), scale.to(dtype), rng, steps)
    return rotations.cpu().numpy(), translations.cpu().numpy(), state["step"]


def render_grasp_grid(manifest_path, runs_root, object_name, destination, draws=48,
                      seed=96231, style=GraspStyle(), device="cpu", reference_split="val",
                      checkpoint=None, steps=1):
    """Draw held-out positive poses and unfiltered proposals in matched panels."""
    if draws < 1 or steps < 1 or style.grasp_width <= 0 or style.view_scale <= 0:
        raise ValueError("Draw count, steps, grasp width, and view scale must be positive")
    if (checkpoint is None) == (runs_root is None):
        raise ValueError("Provide exactly one of runs_root or checkpoint")
    single_method = checkpoint is not None
    checkpoint_state = None
    panel_specs = PANELS
    if single_method:
        checkpoint = Path(checkpoint)
        checkpoint_state = torch.load(checkpoint, map_location=device, weights_only=False)
        method = checkpoint_state["method"]
        if method not in METHOD_TITLES:
            raise ValueError(f"Unknown checkpoint method: {method}")
        panel_specs = (PANELS[0], (method, steps, METHOD_TITLES[method]))
    data = SDFData(manifest_path, device)
    matches = [obj for obj in data.objects if obj["id"].split("_")[0].lower() == object_name.lower()]
    if len(matches) != 1:
        raise ValueError(f"Expected one object named {object_name}; found {len(matches)}")
    obj = matches[0]
    record = next(r for r in data.manifest["objects"] if r["id"] == obj["id"])
    mesh = load_mesh(record["mesh_path"], record["mesh_scale"])
    low = np.asarray(data.manifest["translation_min"])
    high = np.asarray(data.manifest["translation_max"])
    sdf = obj["sdf"].expand(draws, -1, -1, -1)
    scale = obj["scale"].expand(draws)
    panels = []
    for method, panel_steps, title in panel_specs:
        if method == "reference":
            chosen = obj["indices"][reference_split][:draws]
            if len(chosen) < draws:
                raise ValueError(f"{object_name} has only {len(chosen)} positive {reference_split} grasps")
            rotation = obj["r"][chosen].cpu().numpy()
            normalized = obj["p"][chosen].cpu().numpy()
            with np.load(record["cache"]) as cache:
                source_indices = cache["positive_source_indices"][chosen.cpu().numpy()].tolist()
            updates = None
        else:
            panel_checkpoint = checkpoint if single_method else Path(runs_root) / method / "last.pt"
            if not panel_checkpoint.is_file():
                raise FileNotFoundError(panel_checkpoint)
            rotation, normalized, updates = load_panel(panel_checkpoint, manifest_path, sdf, scale,
                                                       panel_steps, seed, device,
                                                       checkpoint_state if single_method else None)
        metric_translation = (0.5 * (normalized + 1) * (high-low) + low +
                              np.asarray(obj["centroid"]))
        panels.append({"method": method, "steps": panel_steps, "title": title,
                       "updates": updates, "segments": transform_segments(rotation, metric_translation),
                       "checkpoint": str(panel_checkpoint.resolve()) if method != "reference" else None,
                       "checkpoint_sha256": sha256(panel_checkpoint) if method != "reference" else None,
                       "reference_split": reference_split if method == "reference" else None,
                       "reference_source_indices": source_indices if method == "reference" else None})

    center = mesh.bounds.mean(0)
    radius = max(float(mesh.extents.max()) * style.view_scale, 0.11)
    limits = np.stack((center - radius, center + radius), axis=-1)
    base = np.asarray(to_rgb(style.object_color))
    lighting = np.asarray([0.35, -0.45, 0.82])
    lighting /= np.linalg.norm(lighting)
    shade = 0.65 + 0.35 * np.maximum(mesh.face_normals @ lighting, 0)
    colors = np.clip(base[None] * shade[:, None], 0, 1)
    fig = plt.figure(figsize=(10, 5.4) if single_method else (15, 9.2),
                     facecolor=style.background_color)
    for index, panel in enumerate(panels):
        ax = fig.add_subplot(1 if single_method else 2, 2 if single_method else 3,
                             index + 1, projection="3d", facecolor=style.background_color)
        segments = panel["segments"].reshape(-1, 2, 3)
        front, behind = split_by_visibility(mesh, segments, style.elevation, style.azimuth)
        # Draw by geometric visibility; faint rear strokes keep dense proposals legible.
        ax.computed_zorder = False
        if len(behind):
            ax.add_collection3d(Line3DCollection(behind, colors=style.grasp_color,
                                                  linewidths=style.grasp_width * 0.72,
                                                  alpha=style.occluded_alpha, zorder=1))
        ax.add_collection3d(Poly3DCollection(mesh.triangles, facecolors=colors,
                                             edgecolors="none", alpha=style.object_alpha,
                                             zsort="average", zorder=2))
        if len(front):
            ax.add_collection3d(Line3DCollection(front, colors=style.grasp_color,
                                                  linewidths=style.grasp_width,
                                                  alpha=style.grasp_alpha, zorder=3))
        ax.set(xlim=limits[0], ylim=limits[1], zlim=limits[2])
        ax.set_box_aspect((1, 1, 1), zoom=1.22)
        ax.view_init(elev=style.elevation, azim=style.azimuth)
        ax.set_axis_off()
        visible = ((panel["segments"] >= limits[:, 0]) &
                   (panel["segments"] <= limits[:, 1])).all(-1).any((1, 2))
        panel["visible_draws"] = int(visible.sum())
        heading = panel["title"] if panel["method"] == "reference" else f"{panel['title']}  |  {panel['steps']} NFE"
        footer = (f"{draws} held-out positive labels · {reference_split}" if panel["method"] == "reference" else
                  f"{draws} draws · {panel['visible_draws']} with endpoints in frame · "
                  f"{panel['updates']} update{'s' if panel['updates'] != 1 else ''}")
        ax.set_title(heading, fontsize=13, pad=8)
        ax.text2D(0.04, 0.03, footer,
                  transform=ax.transAxes, fontsize=9)
    fig.suptitle(f"{object_name.title()} · grasp proposals", fontsize=17, y=0.985)
    note = ("Shared view and scale · Unfiltered proposals · Not physical grasp success" if single_method else
            "Shared camera and object-centred scale · Lines show open gripper outlines · "
            "Off-frame proposals remain in the sample · Not a grasp-success evaluation")
    fig.text(0.5, 0.018, note, ha="center", fontsize=9 if single_method else 10)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.08 if single_method else 0.055,
                        top=0.88 if single_method else 0.92, wspace=0.01, hspace=0.13)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=190, facecolor=style.background_color)
    fig.savefig(destination.with_suffix(".pdf"), facecolor=style.background_color)
    plt.close(fig)
    write_json(destination.with_suffix(".json"), {
        "object": obj["id"], "source_manifest": str(Path(manifest_path).resolve()),
        "source_manifest_sha256": sha256(manifest_path), "seed": seed, "draws_per_panel": draws,
        "reference_split": reference_split, "single_method": single_method,
        "style": vars(style), "axis_limits_m": limits.tolist(), "panels": panels_for_receipt(panels),
        "figure_sha256": sha256(destination), "physical_success_measured": False})
    return destination


def panels_for_receipt(panels):
    return [{k: v for k, v in panel.items() if k != "segments"} for panel in panels]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs-root", help="Directory with all six method checkpoints")
    source.add_argument("--checkpoint", help="One method checkpoint for a reference/proposal pair")
    parser.add_argument("--object", choices=("mug", "table"), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--draws", type=int, default=48)
    parser.add_argument("--steps", type=int, default=1, help="Sampling steps in single-checkpoint mode")
    parser.add_argument("--seed", type=int, default=96231)
    parser.add_argument("--reference-split", choices=("val", "test"), default="val")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--object-color", default=GraspStyle.object_color)
    parser.add_argument("--grasp-color", default=GraspStyle.grasp_color)
    parser.add_argument("--background-color", default=GraspStyle.background_color)
    parser.add_argument("--object-alpha", type=float, default=GraspStyle.object_alpha)
    parser.add_argument("--grasp-alpha", type=float, default=GraspStyle.grasp_alpha)
    parser.add_argument("--grasp-width", type=float, default=GraspStyle.grasp_width)
    parser.add_argument("--occluded-alpha", type=float, default=GraspStyle.occluded_alpha)
    parser.add_argument("--elevation", type=float, default=GraspStyle.elevation)
    parser.add_argument("--azimuth", type=float, default=GraspStyle.azimuth)
    parser.add_argument("--view-scale", type=float, default=GraspStyle.view_scale)
    args = parser.parse_args()
    style = GraspStyle(**{key: getattr(args, key) for key in vars(GraspStyle())})
    print(render_grasp_grid(args.manifest, args.runs_root, args.object, args.out,
                            args.draws, args.seed, style, args.device, args.reference_split,
                            args.checkpoint, args.steps))


if __name__ == "__main__":
    main()
