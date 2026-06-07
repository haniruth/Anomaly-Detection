#!/usr/bin/env python
"""Generate coursework-required feature and anomaly-score visualizations.

The script uses the saved XD-Violence FeatureUMIL best-checkpoint results:

1. UMAP and t-SNE projections of segment-level model features, colored by
   abnormal/normal video label and sized by a weak-label loss proxy.
2. Per-video anomaly score curves over temporal feature segments.

The XD run uses coarse repeated video labels at segment level. These plots are
therefore suitable as qualitative coursework visualizations, not official
frame-level XD-Violence evaluation figures.
"""

from __future__ import annotations

import argparse
import csv
import math
import pickle
import random
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from umap import UMAP


PROJECT_ROOT = Path(__file__).resolve().parents[2]
UMIL_ROOT = Path(__file__).resolve().parents[1]
if str(UMIL_ROOT) not in sys.path:
    sys.path.insert(0, str(UMIL_ROOT))

from models.feature_umil import FeatureUMIL  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot UMAP/t-SNE features and selected anomaly score curves for XD FeatureUMIL."
    )
    parser.add_argument(
        "--score-pkl",
        type=Path,
        default=PROJECT_ROOT / "results and visualization/xd_i3d_feature_umil_surrey/mil_epoch_44.pkl",
        help="Saved best-checkpoint XD score pickle.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "surrey_xd_i3d_umil_pth/best.pth",
        help="Saved XD FeatureUMIL checkpoint used to extract feature_v embeddings.",
    )
    parser.add_argument(
        "--feature-root",
        type=Path,
        default=Path("data/i3d-features"),
        help="Root directory containing RGBTest crop feature .npy files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results and visualization/summary",
        help="Directory for generated plots and CSV artifacts.",
    )
    parser.add_argument("--feature-crops", type=int, default=5)
    parser.add_argument("--per-video-points", type=int, default=8)
    parser.add_argument("--max-embed-points", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    return parser.parse_args()


def load_scores(path: Path) -> dict:
    with path.open("rb") as fin:
        scores = pickle.load(fin)
    required = {"prd", "cls", "label"}
    missing = required.difference(scores)
    if missing:
        raise KeyError(f"{path} is missing keys: {sorted(missing)}")
    return scores


def anomaly_score_array(scores: dict, name: str) -> np.ndarray:
    values = np.asarray(scores["prd"][name], dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError(f"Expected [T, 2] probabilities for {name}, got {values.shape}")
    return values[:, 1]


def label_name(label: int) -> str:
    return "Abnormal" if int(label) else "Normal"


def weak_label_loss_proxy(anomaly_scores: np.ndarray, label: int) -> np.ndarray:
    eps = 1e-6
    anomaly_scores = np.clip(anomaly_scores.astype(np.float32), eps, 1.0 - eps)
    if int(label):
        return -np.log(anomaly_scores)
    return -np.log(1.0 - anomaly_scores)


def load_average_crop_features(feature_root: Path, rel_base: str, crops: int) -> np.ndarray:
    arrays = []
    for crop_idx in range(crops):
        path = feature_root / f"{rel_base}__{crop_idx}.npy"
        if not path.exists():
            raise FileNotFoundError(path)
        arrays.append(np.load(path).astype(np.float32, copy=False))
    min_len = min(arr.shape[0] for arr in arrays)
    feat_dim = arrays[0].shape[1]
    for path_array in arrays:
        if path_array.ndim != 2 or path_array.shape[1] != feat_dim:
            raise ValueError(f"Inconsistent feature shape for {rel_base}")
    return np.stack([arr[:min_len] for arr in arrays], axis=0).mean(axis=0)


def choose_segment_indices(scores: np.ndarray, losses: np.ndarray, per_video_points: int) -> np.ndarray:
    total = len(scores)
    if total <= per_video_points:
        return np.arange(total, dtype=np.int64)

    high_loss_count = max(1, per_video_points // 2)
    temporal_count = per_video_points - high_loss_count
    high_loss = np.argsort(losses)[-high_loss_count:]
    temporal = np.linspace(0, total - 1, temporal_count, dtype=np.int64) if temporal_count else np.array([], dtype=np.int64)
    chosen = np.unique(np.concatenate([high_loss.astype(np.int64), temporal]))

    if len(chosen) < per_video_points:
        remaining = np.setdiff1d(np.arange(total, dtype=np.int64), chosen)
        fill = remaining[np.linspace(0, len(remaining) - 1, per_video_points - len(chosen), dtype=np.int64)]
        chosen = np.unique(np.concatenate([chosen, fill]))
    return np.sort(chosen[:per_video_points])


def build_model(checkpoint_path: Path, device: torch.device) -> FeatureUMIL:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    run_args = checkpoint.get("args", {})
    model = FeatureUMIL(
        input_dim=int(run_args.get("feature_dim", 1024)),
        embed_dim=int(run_args.get("embed_dim", 512)),
        dropout=float(run_args.get("dropout", 0.3)),
    )
    model.load_state_dict(checkpoint["model"], strict=False)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def collect_embedding_points(args: argparse.Namespace, scores: dict) -> list[dict]:
    requested_device = torch.device(args.device)
    if requested_device.type == "cuda" and not torch.cuda.is_available():
        requested_device = torch.device("cpu")
    model = build_model(args.checkpoint, requested_device)

    rows: list[dict] = []
    for video_idx, name in enumerate(scores["prd"]):
        label = int(scores["label"][name])
        score_curve = anomaly_score_array(scores, name)
        losses = weak_label_loss_proxy(score_curve, label)
        chosen = choose_segment_indices(score_curve, losses, args.per_video_points)

        features = load_average_crop_features(args.feature_root, name, args.feature_crops)
        if len(features) != len(score_curve):
            limit = min(len(features), len(score_curve))
            features = features[:limit]
            score_curve = score_curve[:limit]
            losses = losses[:limit]
            chosen = chosen[chosen < limit]

        batch = torch.from_numpy(features[None]).to(requested_device)
        output = model(batch)
        embedding = output["feature_v"][0].detach().cpu().numpy()

        for seg_idx in chosen:
            rows.append(
                {
                    "video": name,
                    "segment_index": int(seg_idx),
                    "label": label,
                    "label_name": label_name(label),
                    "anomaly_score": float(score_curve[seg_idx]),
                    "loss_proxy": float(losses[seg_idx]),
                    "embedding": embedding[seg_idx].astype(np.float32, copy=False),
                }
            )

        if (video_idx + 1) % 100 == 0:
            print(f"processed {video_idx + 1}/{len(scores['prd'])} videos")

    return balanced_sample_rows(rows, args.max_embed_points, args.seed)


def balanced_sample_rows(rows: list[dict], max_points: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_label = {0: [], 1: []}
    for row in rows:
        by_label[int(row["label"])].append(row)

    per_label = max_points // 2
    sampled = []
    for label in [0, 1]:
        label_rows = by_label[label]
        if len(label_rows) > per_label:
            sampled.extend(rng.sample(label_rows, per_label))
        else:
            sampled.extend(label_rows)
    rng.shuffle(sampled)
    return sampled


def project_embeddings(rows: list[dict], seed: int) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.stack([row["embedding"] for row in rows], axis=0)
    matrix = StandardScaler().fit_transform(matrix)
    n_components = min(50, matrix.shape[1], matrix.shape[0] - 1)
    matrix = PCA(n_components=n_components, random_state=seed).fit_transform(matrix)

    umap_xy = UMAP(
        n_components=2,
        n_neighbors=25,
        min_dist=0.15,
        metric="euclidean",
        random_state=seed,
        n_jobs=1,
    ).fit_transform(matrix)

    perplexity = min(35, max(5, (matrix.shape[0] - 1) // 3))
    tsne_xy = TSNE(
        n_components=2,
        perplexity=perplexity,
        learning_rate="auto",
        init="pca",
        random_state=seed,
        max_iter=1000,
    ).fit_transform(matrix)

    return umap_xy, tsne_xy


def normalize_sizes(losses: np.ndarray) -> np.ndarray:
    clipped = np.clip(losses, np.percentile(losses, 5), np.percentile(losses, 95))
    denom = clipped.max() - clipped.min()
    if denom <= 0:
        return np.full_like(clipped, 16.0)
    return 10.0 + 34.0 * (clipped - clipped.min()) / denom


def plot_embedding_projection(rows: list[dict], umap_xy: np.ndarray, tsne_xy: np.ndarray, out_dir: Path) -> None:
    labels = np.asarray([row["label"] for row in rows])
    losses = np.asarray([row["loss_proxy"] for row in rows], dtype=np.float32)
    sizes = normalize_sizes(losses)
    colors = {0: "#2563eb", 1: "#dc2626"}
    names = {0: "Normal", 1: "Abnormal"}

    for xy, title in zip(
        [umap_xy, tsne_xy],
        ["UMAP of FeatureUMIL segment embeddings", "t-SNE of FeatureUMIL segment embeddings"],
    ):
        fig, ax = plt.subplots(1, 1, figsize=(6.5, 5.8), constrained_layout=True)
        for label in [0, 1]:
            mask = labels == label
            ax.scatter(
                xy[mask, 0],
                xy[mask, 1],
                s=sizes[mask],
                c=colors[label],
                alpha=0.58,
                linewidths=0,
                label=f"{names[label]} (n={mask.sum()})",
            )
        ax.set_xlabel("component 1")
        ax.set_ylabel("component 2")
        ax.grid(True, color="#e5e7eb", linewidth=0.7)
        ax.legend(loc="best", frameon=True)

        filename = title
        for ext in ["png", "svg"]:
            fig.savefig(out_dir / f"{filename}.{ext}", dpi=220)
        plt.close(fig)


def write_embedding_csv(rows: list[dict], umap_xy: np.ndarray, tsne_xy: np.ndarray, out_dir: Path) -> None:
    csv_path = out_dir / "xd_i3d_feature_umap_tsne_points.csv"
    fieldnames = [
        "video",
        "segment_index",
        "label",
        "label_name",
        "anomaly_score",
        "loss_proxy",
        "umap_1",
        "umap_2",
        "tsne_1",
        "tsne_2",
    ]
    with csv_path.open("w", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=fieldnames)
        writer.writeheader()
        for idx, row in enumerate(rows):
            writer.writerow(
                {
                    "video": row["video"],
                    "segment_index": row["segment_index"],
                    "label": row["label"],
                    "label_name": row["label_name"],
                    "anomaly_score": f"{row['anomaly_score']:.8f}",
                    "loss_proxy": f"{row['loss_proxy']:.8f}",
                    "umap_1": f"{umap_xy[idx, 0]:.8f}",
                    "umap_2": f"{umap_xy[idx, 1]:.8f}",
                    "tsne_1": f"{tsne_xy[idx, 0]:.8f}",
                    "tsne_2": f"{tsne_xy[idx, 1]:.8f}",
                }
            )


def video_summary_rows(scores: dict) -> list[dict]:
    rows = []
    for name in scores["prd"]:
        label = int(scores["label"][name])
        curve = anomaly_score_array(scores, name)
        rows.append(
            {
                "video": name,
                "label": label,
                "label_name": label_name(label),
                "segments": len(curve),
                "mean_score": float(np.mean(curve)),
                "max_score": float(np.max(curve)),
                "min_score": float(np.min(curve)),
                "peak_segment": int(np.argmax(curve)),
            }
        )
    return rows


def select_score_curve_videos(scores: dict) -> list[tuple[str, str]]:
    summaries = video_summary_rows(scores)
    normal = [row for row in summaries if row["label"] == 0]
    abnormal = [row for row in summaries if row["label"] == 1]

    picks: list[tuple[str, str]] = []
    picks.append((min(normal, key=lambda row: row["max_score"])["video"], "low-score normal"))
    picks.append((max(normal, key=lambda row: row["max_score"])["video"], "hard normal"))
    picks.append((max(abnormal, key=lambda row: row["max_score"])["video"], "peak abnormal"))
    picks.append((max(abnormal, key=lambda row: row["mean_score"])["video"], "sustained abnormal"))
    picks.append((min(abnormal, key=lambda row: row["max_score"])["video"], "low-score abnormal"))

    normal_by_mean = sorted(normal, key=lambda row: row["mean_score"])
    picks.append((normal_by_mean[len(normal_by_mean) // 2]["video"], "typical normal"))

    deduped = []
    seen = set()
    for name, reason in picks:
        if name not in seen:
            deduped.append((name, reason))
            seen.add(name)
    return deduped[:6]


def short_video_name(name: str, width: int = 42) -> str:
    base = name.split("/", 1)[-1]
    if "_label_" in base:
        base = base.split("_label_", 1)[0]
    return "\n".join(textwrap.wrap(base, width=width, break_long_words=False))


def plot_score_curves(scores: dict, out_dir: Path) -> list[tuple[str, str]]:
    picks = select_score_curve_videos(scores)
    colors = {0: "#2563eb", 1: "#dc2626"}

    for name, reason in picks:
        fig, ax = plt.subplots(1, 1, figsize=(6, 4), constrained_layout=True)
        label = int(scores["label"][name])
        curve = anomaly_score_array(scores, name)
        x = np.arange(len(curve))
        ax.plot(x, curve, color=colors[label], linewidth=1.5)
        ax.fill_between(x, curve, 0, color=colors[label], alpha=0.16)
        ax.axhline(0.5, color="#374151", linestyle="--", linewidth=0.9, alpha=0.8)
        peak = int(np.argmax(curve))
        ax.axvline(peak, color="#111827", linewidth=0.8, alpha=0.45)
        
        ax.set_xlabel("temporal segment")
        ax.set_ylabel("anomaly score")
        ax.set_ylim(0, 1.02)
        ax.grid(True, color="#e5e7eb", linewidth=0.7)

        clean_reason = reason.replace(" ", "_")
        clean_name = name.split("/")[-1].replace(" ", "_")
        filename = f"Anomaly_Score_Curve_{clean_reason}_{clean_name}"

        for ext in ["png", "svg"]:
            fig.savefig(out_dir / f"{filename}.{ext}", dpi=220)
        plt.close(fig)
    return picks


def write_score_curve_csv(scores: dict, picks: list[tuple[str, str]], out_dir: Path) -> None:
    with (out_dir / "xd_i3d_selected_video_anomaly_score_curves.csv").open("w", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(["video", "selection_reason", "label", "label_name", "segment_index", "anomaly_score"])
        for name, reason in picks:
            label = int(scores["label"][name])
            for segment_index, value in enumerate(anomaly_score_array(scores, name)):
                writer.writerow([name, reason, label, label_name(label), segment_index, f"{float(value):.8f}"])


def write_summary(args: argparse.Namespace, rows: list[dict], picks: list[tuple[str, str]]) -> None:
    summary_path = args.output_dir / "COURSEWORK_VISUALIZATION_SUMMARY.txt"
    labels = [int(row["label"]) for row in rows]
    with summary_path.open("w") as fout:
        fout.write("Coursework visualization artifacts\n")
        fout.write("==================================\n\n")
        fout.write(f"Source score pickle: {args.score_pkl}\n")
        fout.write(f"Source checkpoint: {args.checkpoint}\n")
        fout.write(f"Feature root: {args.feature_root}\n\n")
        fout.write("Generated files:\n")
        fout.write("- Image files are saved individually based on video name or component type.\n")
        fout.write(f"- {args.output_dir / 'xd_i3d_feature_umap_tsne_points.csv'}\n")
        fout.write(f"- {args.output_dir / 'xd_i3d_selected_video_anomaly_score_curves.csv'}\n")
        fout.write("\nEmbedding sample:\n")
        fout.write(f"- total points: {len(rows)}\n")
        fout.write(f"- normal points: {labels.count(0)}\n")
        fout.write(f"- abnormal points: {labels.count(1)}\n\n")
        fout.write("Selected score-curve videos:\n")
        for name, reason in picks:
            fout.write(f"- {label_name(int(load_scores(args.score_pkl)['label'][name]))}: {reason}: {name}\n")
        fout.write(
            "\nNote: XD labels are repeated video-level labels at segment level, so loss_proxy is a "
            "weak-label BCE proxy for visualization rather than temporal ground-truth loss.\n"
        )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    scores = load_scores(args.score_pkl)
    picks = plot_score_curves(scores, args.output_dir)
    write_score_curve_csv(scores, picks, args.output_dir)

    rows = collect_embedding_points(args, scores)
    umap_xy, tsne_xy = project_embeddings(rows, args.seed)
    plot_embedding_projection(rows, umap_xy, tsne_xy, args.output_dir)
    write_embedding_csv(rows, umap_xy, tsne_xy, args.output_dir)
    write_summary(args, rows, picks)

    print(f"wrote coursework visualizations to {args.output_dir}")


if __name__ == "__main__":
    main()
