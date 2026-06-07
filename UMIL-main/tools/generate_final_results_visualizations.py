#!/usr/bin/env python
"""Generate final coursework result visualizations.

Outputs are written under:
    AML--Anomaly-Detection/final results/

The figures are qualitative/report artifacts. UCF uses frame-level labels.
XD-Violence uses the current coarse segment labels produced from video-level
labels because official frame-level XD temporal annotations are not available
in this local pipeline.
"""

from __future__ import annotations

import argparse
import csv
import pickle
import random
import re
import sys
import textwrap
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from umap import UMAP


PROJECT_ROOT = Path(__file__).resolve().parents[2]
UMIL_ROOT = Path(__file__).resolve().parents[1]
if str(UMIL_ROOT) not in sys.path:
    sys.path.insert(0, str(UMIL_ROOT))

from models.feature_umil import FeatureUMIL  # noqa: E402


XD_CODE_TO_CLASS = {
    "A": "Normal",
    "B1": "Fighting",
    "B2": "Shooting",
    "B4": "Riot",
    "B5": "Abuse",
    "B6": "Car accident",
    "G": "Explosion",
}
XD_CLASS_CODES = ["A", "B1", "B2", "B4", "B5", "B6", "G"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "final results",
    )
    parser.add_argument(
        "--xd-score-pkl",
        type=Path,
        default=PROJECT_ROOT / "results and visualization/xd_i3d_text_umil_surrey/mil_epoch_17.pkl",
    )
    parser.add_argument(
        "--xd-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "surrey_xd_i3d_text_umil_pth/best.pth",
    )
    parser.add_argument(
        "--xd-feature-root",
        type=Path,
        default=Path("data/i3d-features"),
    )
    parser.add_argument(
        "--ucf-score-pkl",
        type=Path,
        default=PROJECT_ROOT / "results and visualization/ucf_baseline_umil/surrey_remote/mil_epoch_26.pkl",
    )
    parser.add_argument(
        "--ucf-label-file",
        type=Path,
        default=PROJECT_ROOT / "UMIL-main/labels/UCF_test.txt",
    )
    parser.add_argument("--feature-crops", type=int, default=5)
    parser.add_argument("--per-video-points", type=int, default=8)
    parser.add_argument("--max-embed-points", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    return parser.parse_args()


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "svg.fonttype": "none",
            "axes.edgecolor": "#374151",
            "axes.linewidth": 0.8,
        }
    )


def load_pickle(path: Path) -> dict:
    with path.open("rb") as fin:
        return pickle.load(fin)


def postpress(curve: np.ndarray, seg_size: int = 32) -> np.ndarray:
    length = curve.shape[0]
    window_size = max(1, length // seg_size)
    new_curve = np.zeros_like(curve, dtype=np.float32)
    for i in range(seg_size):
        start = window_size * i
        end = min(window_size * (i + 1), length)
        if start < length:
            new_curve[start:end] = float(np.mean(curve[start:end]))
    if length > window_size * seg_size:
        new_curve[seg_size * window_size :] = float(np.mean(curve[seg_size * window_size :]))
    return new_curve


def label_name(label: int) -> str:
    return "Abnormal" if int(label) else "Normal"


def weak_label_loss(scores: np.ndarray, label: int) -> np.ndarray:
    eps = 1e-6
    scores = np.clip(scores.astype(np.float32), eps, 1.0 - eps)
    if int(label):
        return -np.log(scores)
    return -np.log(1.0 - scores)


def xd_anomaly_scores(scores: dict, video: str) -> np.ndarray:
    prd = np.asarray(scores["prd"][video], dtype=np.float32)
    cls = np.asarray(scores.get("cls", {}).get(video, np.zeros_like(prd)), dtype=np.float32)
    return prd[:, 1] + 0.0 * cls[:, 1]


def load_average_crop_features(feature_root: Path, rel_base: str, crops: int) -> np.ndarray:
    arrays = []
    for crop_idx in range(crops):
        path = feature_root / f"{rel_base}__{crop_idx}.npy"
        if not path.exists():
            raise FileNotFoundError(path)
        arrays.append(np.load(path).astype(np.float32, copy=False))
    min_len = min(arr.shape[0] for arr in arrays)
    feat_dim = arrays[0].shape[1]
    for arr in arrays:
        if arr.ndim != 2 or arr.shape[1] != feat_dim:
            raise ValueError(f"Inconsistent crop shape for {rel_base}")
    return np.stack([arr[:min_len] for arr in arrays], axis=0).mean(axis=0)


def build_feature_model(checkpoint_path: Path, device: torch.device) -> FeatureUMIL:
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


def build_untrained_feature_model(args: argparse.Namespace, device: torch.device) -> FeatureUMIL:
    torch.manual_seed(args.seed)
    model = FeatureUMIL(input_dim=1024, embed_dim=512, dropout=0.3)
    model.to(device)
    model.eval()
    return model


def choose_segment_indices(scores: np.ndarray, losses: np.ndarray, per_video_points: int) -> np.ndarray:
    total = len(scores)
    if total <= per_video_points:
        return np.arange(total, dtype=np.int64)
    high_loss_count = max(1, per_video_points // 2)
    temporal_count = per_video_points - high_loss_count
    high_loss = np.argsort(losses)[-high_loss_count:].astype(np.int64)
    temporal = (
        np.linspace(0, total - 1, temporal_count, dtype=np.int64)
        if temporal_count
        else np.array([], dtype=np.int64)
    )
    chosen = np.unique(np.concatenate([high_loss, temporal]))
    if len(chosen) < per_video_points:
        remaining = np.setdiff1d(np.arange(total, dtype=np.int64), chosen)
        fill = remaining[np.linspace(0, len(remaining) - 1, per_video_points - len(chosen), dtype=np.int64)]
        chosen = np.unique(np.concatenate([chosen, fill]))
    return np.sort(chosen[:per_video_points])


def balanced_sample(rows: list[dict], max_points: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_label = {0: [], 1: []}
    for row in rows:
        by_label[int(row["label"])].append(row)
    per_label = max_points // 2
    sampled = []
    for label in [0, 1]:
        label_rows = by_label[label]
        sampled.extend(rng.sample(label_rows, per_label) if len(label_rows) > per_label else label_rows)
    rng.shuffle(sampled)
    return sampled


@torch.no_grad()
def collect_xd_embedding_rows(args: argparse.Namespace, scores: dict) -> list[dict]:
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    before_model = build_untrained_feature_model(args, device)
    trained_model = build_feature_model(args.xd_checkpoint, device)
    rows: list[dict] = []
    for video_idx, name in enumerate(scores["prd"]):
        label = int(scores["label"][name])
        score_curve = xd_anomaly_scores(scores, name)
        losses = weak_label_loss(score_curve, label)
        features = load_average_crop_features(args.xd_feature_root, name, args.feature_crops)
        limit = min(len(features), len(score_curve))
        features = features[:limit]
        score_curve = score_curve[:limit]
        losses = losses[:limit]
        chosen = choose_segment_indices(score_curve, losses, args.per_video_points)

        batch = torch.from_numpy(features[None]).to(device)
        before_embedding = before_model(batch)["feature_v"][0].detach().cpu().numpy()
        trained_embedding = trained_model(batch)["feature_v"][0].detach().cpu().numpy()
        for seg_idx in chosen:
            rows.append(
                {
                    "video": name,
                    "segment_index": int(seg_idx),
                    "label": label,
                    "label_name": label_name(label),
                    "anomaly_score": float(score_curve[seg_idx]),
                    "loss_proxy": float(losses[seg_idx]),
                    "embedding": trained_embedding[seg_idx].astype(np.float32, copy=False),
                    "embedding_before": before_embedding[seg_idx].astype(np.float32, copy=False),
                    "embedding_after": trained_embedding[seg_idx].astype(np.float32, copy=False),
                }
            )
        if (video_idx + 1) % 100 == 0:
            print(f"feature rows: {video_idx + 1}/{len(scores['prd'])} videos")
    return balanced_sample(rows, args.max_embed_points, args.seed)


def project_rows(rows: list[dict], seed: int, embedding_key: str = "embedding") -> tuple[np.ndarray, np.ndarray]:
    matrix = np.stack([row[embedding_key] for row in rows], axis=0)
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


def plot_before_after_umap(rows: list[dict], before_xy: np.ndarray, after_xy: np.ndarray, out_path: Path) -> None:
    labels = np.asarray([row["label"] for row in rows])
    losses = np.asarray([row["loss_proxy"] for row in rows], dtype=np.float32)
    sizes = loss_marker_sizes(losses)
    colors = {0: "#2563eb", 1: "#dc2626"}
    class_names = {0: "Normal", 1: "Abnormal"}
    panels = [
        ("Before training", before_xy, "Untrained FeatureUMIL representation"),
        ("After training", after_xy, "Best-checkpoint FeatureUMIL representation"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), constrained_layout=True)
    for ax, (panel_label, xy, subtitle) in zip(axes, panels):
        for label in [0, 1]:
            mask = labels == label
            ax.scatter(
                xy[mask, 0],
                xy[mask, 1],
                s=sizes[mask],
                c=colors[label],
                alpha=0.58,
                linewidths=0,
                label=f"{class_names[label]} (n={int(mask.sum())})",
            )
        ax.text(
            0.02,
            0.98,
            f"{panel_label}\n{subtitle}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            weight="bold",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#d1d5db", "alpha": 0.88},
        )
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.grid(True, color="#e5e7eb", linewidth=0.7)
    axes[1].legend(loc="upper right", frameon=True)
    fig.savefig(out_path)
    plt.close(fig)


def write_before_after_umap_csv(
    rows: list[dict], before_xy: np.ndarray, after_xy: np.ndarray, out_path: Path
) -> None:
    with out_path.open("w", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(
            [
                "video",
                "segment_index",
                "label",
                "label_name",
                "anomaly_score",
                "loss_proxy",
                "before_umap_1",
                "before_umap_2",
                "after_umap_1",
                "after_umap_2",
            ]
        )
        for idx, row in enumerate(rows):
            writer.writerow(
                [
                    row["video"],
                    row["segment_index"],
                    row["label"],
                    row["label_name"],
                    f"{row['anomaly_score']:.8f}",
                    f"{row['loss_proxy']:.8f}",
                    f"{before_xy[idx, 0]:.8f}",
                    f"{before_xy[idx, 1]:.8f}",
                    f"{after_xy[idx, 0]:.8f}",
                    f"{after_xy[idx, 1]:.8f}",
                ]
            )


def loss_marker_sizes(losses: np.ndarray) -> np.ndarray:
    clipped = np.clip(losses, np.percentile(losses, 5), np.percentile(losses, 95))
    denom = max(float(clipped.max() - clipped.min()), 1e-8)
    return 9.0 + 32.0 * (clipped - clipped.min()) / denom


def plot_projection(rows: list[dict], xy: np.ndarray, name: str, out_path: Path) -> None:
    labels = np.asarray([row["label"] for row in rows])
    losses = np.asarray([row["loss_proxy"] for row in rows], dtype=np.float32)
    sizes = loss_marker_sizes(losses)
    colors = {0: "#2563eb", 1: "#dc2626"}
    class_names = {0: "Normal", 1: "Abnormal"}

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), constrained_layout=True)
    for label in [0, 1]:
        mask = labels == label
        axes[0].scatter(
            xy[mask, 0],
            xy[mask, 1],
            s=sizes[mask],
            c=colors[label],
            alpha=0.58,
            linewidths=0,
            label=f"{class_names[label]} (n={int(mask.sum())})",
        )
    axes[0].legend(loc="upper right", frameon=True)
    axes[0].text(0.02, 0.96, "Class label", transform=axes[0].transAxes, va="top", weight="bold")

    scatter = axes[1].scatter(
        xy[:, 0],
        xy[:, 1],
        s=sizes,
        c=losses,
        cmap="viridis",
        alpha=0.68,
        linewidths=0,
    )
    axes[1].text(0.02, 0.96, "Weak-label BCE loss", transform=axes[1].transAxes, va="top", weight="bold")
    cbar = fig.colorbar(scatter, ax=axes[1], fraction=0.046, pad=0.03)
    cbar.set_label("loss proxy")

    for ax in axes:
        ax.set_xlabel(f"{name} 1")
        ax.set_ylabel(f"{name} 2")
        ax.grid(True, color="#e5e7eb", linewidth=0.7)
    fig.savefig(out_path)
    plt.close(fig)


def write_embedding_csv(rows: list[dict], umap_xy: np.ndarray, tsne_xy: np.ndarray, out_path: Path) -> None:
    with out_path.open("w", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(
            [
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
        )
        for idx, row in enumerate(rows):
            writer.writerow(
                [
                    row["video"],
                    row["segment_index"],
                    row["label"],
                    row["label_name"],
                    f"{row['anomaly_score']:.8f}",
                    f"{row['loss_proxy']:.8f}",
                    f"{umap_xy[idx, 0]:.8f}",
                    f"{umap_xy[idx, 1]:.8f}",
                    f"{tsne_xy[idx, 0]:.8f}",
                    f"{tsne_xy[idx, 1]:.8f}",
                ]
            )


def xd_video_summaries(scores: dict) -> list[dict]:
    rows = []
    for name in scores["prd"]:
        curve = xd_anomaly_scores(scores, name)
        label = int(scores["label"][name])
        rows.append(
            {
                "video": name,
                "label": label,
                "label_name": label_name(label),
                "segments": len(curve),
                "mean_score": float(np.mean(curve)),
                "max_score": float(np.max(curve)),
                "peak_segment": int(np.argmax(curve)),
            }
        )
    return rows


def choose_curve_videos(rows: list[dict]) -> list[tuple[str, str]]:
    normal = [row for row in rows if row["label"] == 0]
    abnormal = [row for row in rows if row["label"] == 1]
    picks = [
        (min(normal, key=lambda row: row["max_score"])["video"], "low-score normal"),
        (max(normal, key=lambda row: row["max_score"])["video"], "hard normal"),
        (max(abnormal, key=lambda row: row["max_score"])["video"], "peak abnormal"),
        (max(abnormal, key=lambda row: row["mean_score"])["video"], "sustained abnormal"),
        (min(abnormal, key=lambda row: row["max_score"])["video"], "low-score abnormal"),
        (sorted(normal, key=lambda row: row["mean_score"])[len(normal) // 2]["video"], "typical normal"),
    ]
    deduped = []
    seen = set()
    for video, reason in picks:
        if video not in seen:
            deduped.append((video, reason))
            seen.add(video)
    return deduped[:6]


def compact_name(name: str, width: int = 32) -> str:
    base = name.split("/", 1)[-1]
    if "_label_" in base:
        base = base.split("_label_", 1)[0]
    base = base.replace(".mp4", "")
    return "\n".join(textwrap.wrap(base, width=width, break_long_words=False))


def plot_xd_curves(scores: dict, out_path: Path, csv_path: Path) -> None:
    picks = choose_curve_videos(xd_video_summaries(scores))
    colors = {0: "#2563eb", 1: "#dc2626"}
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), constrained_layout=True)
    with csv_path.open("w", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(["video", "reason", "true_label", "pred_text_label", "segment_index", "anomaly_score"])
        for ax, (video, reason) in zip(axes.flat, picks):
            label = int(scores["label"][video])
            curve = xd_anomaly_scores(scores, video)
            x = np.arange(len(curve))
            ax.plot(x, curve, color=colors[label], linewidth=1.35)
            ax.fill_between(x, curve, 0, color=colors[label], alpha=0.14)
            ax.axhline(0.5, color="#374151", linestyle="--", linewidth=0.85, alpha=0.75)
            ax.set_ylim(0, 1.02)
            ax.grid(True, color="#e5e7eb", linewidth=0.7)
            ax.text(
                0.02,
                0.95,
                f"{reason}\n{scores.get('text_label', {}).get(video, label_name(label))}\n{compact_name(video)}",
                transform=ax.transAxes,
                va="top",
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#d1d5db", "alpha": 0.88},
                fontsize=7.5,
            )
            for idx, value in enumerate(curve):
                writer.writerow(
                    [
                        video,
                        reason,
                        scores.get("text_label", {}).get(video, label_name(label)),
                        scores.get("pred_text_label", {}).get(video, ""),
                        idx,
                        f"{float(value):.8f}",
                    ]
                )
    for ax in axes[:, 0]:
        ax.set_ylabel("anomaly score")
    for ax in axes[-1, :]:
        ax.set_xlabel("temporal segment")
    fig.savefig(out_path)
    plt.close(fig)


def parse_ucf_labels(label_file: Path) -> dict[str, np.ndarray]:
    videos = {}
    with label_file.open() as fin:
        for line in fin:
            parts = line.strip().split()
            if not parts:
                continue
            vid = parts[0].split("/")[-1]
            length = int(parts[1])
            gt = np.zeros(length, dtype=np.int8)
            spans = parts[3:]
            for idx in range(0, len(spans), 2):
                start = int(spans[idx])
                end = int(spans[idx + 1])
                if start > 0:
                    gt[start:min(end, length)] = 1
            videos[vid] = gt
    return videos


def ucf_segment_score(scores: dict, video: str) -> np.ndarray:
    p_scores = np.asarray(scores["prd"][video], dtype=np.float32)
    c_scores = np.asarray(scores["cls"][video], dtype=np.float32)
    if p_scores.shape[0] == 1:
        return p_scores[0, :, 1] + 0.0 * c_scores[0, :, 1]
    return p_scores[:, 0, 1] + 0.0 * c_scores[:, 0, 1]


def ucf_frame_curve(seg_scores: np.ndarray, gt_len: int) -> np.ndarray:
    ratio = float(gt_len) / float(len(seg_scores))
    frame_scores = np.zeros(gt_len, dtype=np.float32)
    for idx, value in enumerate(seg_scores):
        start = int(idx * ratio + 0.5)
        end = int((idx + 1) * ratio + 0.5)
        frame_scores[start:min(end, gt_len)] = float(value)
    return postpress(frame_scores, seg_size=32)


def build_ucf_arrays(scores: dict, labels: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    y_true_all = []
    y_score_all = []
    anomaly_video_mask = []
    video_rows = []
    for video, gt in labels.items():
        if video not in scores["prd"]:
            continue
        curve = ucf_frame_curve(ucf_segment_score(scores, video), len(gt))
        y_true_all.extend(gt.tolist())
        y_score_all.extend(curve.tolist())
        is_anomaly_video = int(gt.max() >= 1)
        anomaly_video_mask.extend([is_anomaly_video] * len(gt))
        video_rows.append(
            {
                "video": video,
                "label": is_anomaly_video,
                "label_name": label_name(is_anomaly_video),
                "mean_score": float(np.mean(curve)),
                "max_score": float(np.max(curve)),
                "curve": curve,
                "gt": gt,
            }
        )
    return (
        np.asarray(y_true_all, dtype=np.int8),
        np.asarray(y_score_all, dtype=np.float32),
        np.asarray(anomaly_video_mask, dtype=np.int8),
        video_rows,
    )


def plot_ucf_curves(video_rows: list[dict], out_path: Path, csv_path: Path) -> None:
    picks = choose_curve_videos([{k: v for k, v in row.items() if k not in {"curve", "gt"}} for row in video_rows])
    row_by_video = {row["video"]: row for row in video_rows}
    colors = {0: "#2563eb", 1: "#dc2626"}
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), constrained_layout=True)
    with csv_path.open("w", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(["video", "reason", "label", "frame_index", "anomaly_score", "ground_truth"])
        for ax, (video, reason) in zip(axes.flat, picks):
            row = row_by_video[video]
            curve = row["curve"]
            gt = row["gt"]
            x = np.linspace(0, 100, len(curve))
            ax.plot(x, curve, color=colors[row["label"]], linewidth=1.15)
            ax.fill_between(x, 0, 1, where=gt.astype(bool), color="#f97316", alpha=0.18, step="pre")
            ax.axhline(0.5, color="#374151", linestyle="--", linewidth=0.85, alpha=0.75)
            ax.set_ylim(0, 1.02)
            ax.grid(True, color="#e5e7eb", linewidth=0.7)
            ax.text(
                0.02,
                0.95,
                f"{reason}\n{row['label_name']}\n{compact_name(video)}",
                transform=ax.transAxes,
                va="top",
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#d1d5db", "alpha": 0.88},
                fontsize=7.5,
            )
            for idx, value in enumerate(curve):
                writer.writerow([video, reason, row["label_name"], idx, f"{float(value):.8f}", int(gt[idx])])
    for ax in axes[:, 0]:
        ax.set_ylabel("anomaly score")
    for ax in axes[-1, :]:
        ax.set_xlabel("video progress (%)")
    fig.savefig(out_path)
    plt.close(fig)


def best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    f1 = 2.0 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.argmax(f1))])


def binary_metric_row(
    dataset: str,
    model: str,
    scope: str,
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    threshold_method: str,
) -> dict:
    pred = (y_score >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, pred, average="binary", zero_division=0
    )
    return {
        "dataset": dataset,
        "model": model,
        "scope": scope,
        "threshold_method": threshold_method,
        "threshold": threshold,
        "samples": int(len(y_true)),
        "positives": int(y_true.sum()),
        "negatives": int((1 - y_true).sum()),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float((tp + tn) / max(tp + tn + fp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "ap": float(average_precision_score(y_true, y_score)),
        "auc": float(roc_auc_score(y_true, y_score)),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def build_xd_arrays(scores: dict) -> tuple[np.ndarray, np.ndarray]:
    y_true = []
    y_score = []
    for video in scores["prd"]:
        label = int(scores["label"][video])
        curve = xd_anomaly_scores(scores, video)
        y_true.extend([label] * len(curve))
        y_score.extend(curve.tolist())
    return np.asarray(y_true, dtype=np.int8), np.asarray(y_score, dtype=np.float32)


def plot_binary_confusion(metrics_df: pd.DataFrame, out_path: Path) -> None:
    rows = metrics_df[metrics_df["threshold_method"] == "best_f1_threshold"].reset_index(drop=True)
    fig, axes = plt.subplots(1, len(rows), figsize=(9.6, 4.1), constrained_layout=True)
    if len(rows) == 1:
        axes = [axes]
    for ax, (_, row) in zip(axes, rows.iterrows()):
        matrix = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]], dtype=float)
        im = ax.imshow(matrix, cmap="Blues")
        ax.set_xticks([0, 1], labels=["Pred normal", "Pred abnormal"])
        ax.set_yticks([0, 1], labels=["True normal", "True abnormal"])
        ax.set_xlabel(row["model"])
        total_by_row = matrix.sum(axis=1, keepdims=True)
        pct = np.divide(matrix, np.maximum(total_by_row, 1), out=np.zeros_like(matrix), where=total_by_row > 0)
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{int(matrix[i, j]):,}\n{pct[i, j] * 100:.1f}%",
                    ha="center",
                    va="center",
                    color="#111827",
                    fontsize=8,
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.savefig(out_path)
    plt.close(fig)


def plot_prf1(metrics_df: pd.DataFrame, out_path: Path) -> None:
    rows = metrics_df[metrics_df["threshold_method"] == "best_f1_threshold"].reset_index(drop=True)
    labels = ["UCF baseline", "XD text model"]
    metrics = ["precision", "recall", "f1"]
    x = np.arange(len(metrics))
    width = 0.34
    fig, ax = plt.subplots(1, 1, figsize=(7.2, 4.2), constrained_layout=True)
    for idx, (_, row) in enumerate(rows.iterrows()):
        offset = (idx - 0.5) * width
        values = [row[m] for m in metrics]
        bars = ax.bar(x + offset, values, width=width, label=labels[idx])
        ax.bar_label(bars, labels=[f"{value:.3f}" for value in values], padding=3, fontsize=8)
    ax.set_xticks(x, labels=["Precision", "Recall", "F1"])
    ax.set_ylim(0, 1.10)
    ax.set_ylabel("score")
    ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.7)
    ax.legend(loc="upper right", frameon=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_ap_auc(metrics_df: pd.DataFrame, out_path: Path) -> None:
    rows = metrics_df[metrics_df["threshold_method"] == "best_f1_threshold"].reset_index(drop=True)
    labels = ["UCF baseline", "XD text model"]
    metrics = ["ap", "auc"]
    x = np.arange(len(metrics))
    width = 0.34
    fig, ax = plt.subplots(1, 1, figsize=(6.2, 4.0), constrained_layout=True)
    for idx, (_, row) in enumerate(rows.iterrows()):
        offset = (idx - 0.5) * width
        values = [row[m] for m in metrics]
        bars = ax.bar(x + offset, values, width=width, label=labels[idx])
        ax.bar_label(bars, labels=[f"{value:.3f}" for value in values], padding=3, fontsize=8)
    ax.set_xticks(x, labels=["AP", "AUC"])
    ax.set_ylim(0, 1.10)
    ax.set_ylabel("score")
    ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.7)
    ax.legend(loc="upper left", frameon=True)
    fig.savefig(out_path)
    plt.close(fig)


def primary_xd_code(label_code: str) -> str:
    for token in label_code.split("-"):
        if token in XD_CODE_TO_CLASS:
            return token
    return "A"


def write_text_label_metrics(scores: dict, csv_path: Path, matrix_path: Path) -> None:
    classes = list(scores["text_classes"])
    class_to_idx = {name: idx for idx, name in enumerate(classes)}
    true_primary = []
    pred_top1 = []
    for video in scores["semantic_video"]:
        true_code = primary_xd_code(str(scores["label_code"][video]))
        true_primary.append(class_to_idx[XD_CODE_TO_CLASS[true_code]])
        pred_top1.append(int(np.argmax(np.asarray(scores["semantic_video"][video], dtype=np.float32))))
    report = classification_report(
        true_primary,
        pred_top1,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    rows = []
    for label in classes:
        rows.append(
            {
                "class": label,
                "precision": report[label]["precision"],
                "recall": report[label]["recall"],
                "f1": report[label]["f1-score"],
                "support": int(report[label]["support"]),
            }
        )
    rows.append(
        {
            "class": "top1_primary_accuracy",
            "precision": report["accuracy"],
            "recall": report["accuracy"],
            "f1": report["accuracy"],
            "support": len(true_primary),
        }
    )
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    matrix = confusion_matrix(true_primary, pred_top1, labels=list(range(len(classes))))
    fig, ax = plt.subplots(1, 1, figsize=(7.3, 6.0), constrained_layout=True)
    im = ax.imshow(matrix, cmap="Purples")
    ax.set_xticks(range(len(classes)), labels=classes, rotation=35, ha="right")
    ax.set_yticks(range(len(classes)), labels=classes)
    ax.set_xlabel("Predicted text label")
    ax.set_ylabel("Primary true text label")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(int(matrix[i, j])), ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.savefig(matrix_path)
    plt.close(fig)


def validate_svgs(paths: list[Path]) -> None:
    for path in paths:
        ET.parse(path)


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    figures_dir = args.output_dir / "figures"
    summary_dir = args.output_dir / "summary"
    figures_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    xd_scores = load_pickle(args.xd_score_pkl)
    ucf_scores = load_pickle(args.ucf_score_pkl)
    ucf_labels = parse_ucf_labels(args.ucf_label_file)

    print("collecting learned XD segment embeddings")
    rows = collect_xd_embedding_rows(args, xd_scores)
    umap_xy, tsne_xy = project_rows(rows, args.seed)
    before_umap_xy, _ = project_rows(rows, args.seed, embedding_key="embedding_before")
    after_umap_xy, _ = project_rows(rows, args.seed, embedding_key="embedding_after")
    write_embedding_csv(rows, umap_xy, tsne_xy, summary_dir / "xd_text_umil_feature_embedding_points.csv")
    write_before_after_umap_csv(
        rows,
        before_umap_xy,
        after_umap_xy,
        summary_dir / "xd_text_umil_before_after_umap_points.csv",
    )
    plot_before_after_umap(
        rows,
        before_umap_xy,
        after_umap_xy,
        figures_dir / "xd_text_umil_umap_before_after_loss.svg",
    )
    plot_projection(
        rows,
        umap_xy,
        "UMAP",
        figures_dir / "xd_text_umil_umap_abnormal_normal_loss.svg",
    )
    plot_projection(
        rows,
        tsne_xy,
        "t-SNE",
        figures_dir / "xd_text_umil_tsne_abnormal_normal_loss.svg",
    )

    plot_xd_curves(
        xd_scores,
        figures_dir / "xd_text_umil_selected_video_anomaly_score_curves.svg",
        summary_dir / "xd_text_umil_selected_video_anomaly_score_curves.csv",
    )

    ucf_y_true, ucf_y_score, ucf_video_mask, ucf_video_rows = build_ucf_arrays(ucf_scores, ucf_labels)
    plot_ucf_curves(
        ucf_video_rows,
        figures_dir / "ucf_baseline_selected_video_anomaly_score_curves.svg",
        summary_dir / "ucf_baseline_selected_video_anomaly_score_curves.csv",
    )

    xd_y_true, xd_y_score = build_xd_arrays(xd_scores)
    ucf_best_thr = best_f1_threshold(ucf_y_true, ucf_y_score)
    xd_best_thr = best_f1_threshold(xd_y_true, xd_y_score)
    metric_rows = [
        binary_metric_row(
            "UCF-Crime",
            "Original UMIL baseline",
            "frame_all_test_videos",
            ucf_y_true,
            ucf_y_score,
            0.5,
            "threshold_0.5",
        ),
        binary_metric_row(
            "UCF-Crime",
            "Original UMIL baseline",
            "frame_all_test_videos",
            ucf_y_true,
            ucf_y_score,
            ucf_best_thr,
            "best_f1_threshold",
        ),
        binary_metric_row(
            "XD-Violence",
            "Modified FeatureUMIL + CLIP text",
            "coarse_segment_video_label",
            xd_y_true,
            xd_y_score,
            0.5,
            "threshold_0.5",
        ),
        binary_metric_row(
            "XD-Violence",
            "Modified FeatureUMIL + CLIP text",
            "coarse_segment_video_label",
            xd_y_true,
            xd_y_score,
            xd_best_thr,
            "best_f1_threshold",
        ),
    ]
    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(summary_dir / "binary_confusion_precision_recall_f1_metrics.csv", index=False)

    plot_binary_confusion(metrics_df, figures_dir / "binary_confusion_matrices_ucf_baseline_vs_xd_text_umil.svg")
    plot_prf1(metrics_df, figures_dir / "binary_precision_recall_f1_ucf_baseline_vs_xd_text_umil.svg")
    plot_ap_auc(metrics_df, figures_dir / "binary_ap_auc_ucf_baseline_vs_xd_text_umil.svg")
    write_text_label_metrics(
        xd_scores,
        summary_dir / "xd_text_label_primary_confusion_metrics.csv",
        figures_dir / "xd_text_label_primary_confusion_matrix.svg",
    )

    source_rows = [
        ("xd_score_pkl", args.xd_score_pkl),
        ("xd_checkpoint", args.xd_checkpoint),
        ("xd_feature_root", args.xd_feature_root),
        ("ucf_score_pkl", args.ucf_score_pkl),
        ("ucf_label_file", args.ucf_label_file),
    ]
    with (summary_dir / "FINAL_RESULTS_SUMMARY.txt").open("w") as fout:
        fout.write("Final result visualizations\n")
        fout.write("===========================\n\n")
        fout.write("Sources\n")
        for key, path in source_rows:
            fout.write(f"- {key}: {path}\n")
        fout.write("\nHeadline binary metrics at best-F1 threshold\n")
        for _, row in metrics_df[metrics_df["threshold_method"] == "best_f1_threshold"].iterrows():
            fout.write(
                f"- {row['model']}: threshold={row['threshold']:.6f}, "
                f"precision={row['precision']:.4f}, recall={row['recall']:.4f}, "
                f"F1={row['f1']:.4f}, AP={row['ap']:.4f}, AUC={row['auc']:.4f}\n"
            )
        fout.write(
            "\nNotes\n"
            "- UCF baseline metrics use frame-level UCF-Crime labels.\n"
            "- XD metrics use coarse segment labels repeated from video-level labels.\n"
            "- XD text-label confusion uses the first non-zero filename label as the primary class for display; "
            "multi-label AP/mAP remains the more correct semantic metric.\n"
            "- The before/after UMAP compares an untrained FeatureUMIL representation with the best-checkpoint "
            "FeatureUMIL representation on the same sampled XD temporal segments.\n"
            "- The UMAP/t-SNE loss value is a weak-label BCE proxy from the video-level label and segment anomaly score.\n"
        )

    artifact_rows = []
    for path in sorted(args.output_dir.rglob("*")):
        if path.is_file():
            artifact_rows.append(
                {
                    "relative_path": str(path.relative_to(args.output_dir)),
                    "bytes": path.stat().st_size,
                }
            )
    pd.DataFrame(artifact_rows).to_csv(summary_dir / "ARTIFACT_MANIFEST.tsv", sep="\t", index=False)

    validate_svgs(sorted(figures_dir.glob("*.svg")))
    print(f"wrote final visualizations to {args.output_dir}")


if __name__ == "__main__":
    main()
