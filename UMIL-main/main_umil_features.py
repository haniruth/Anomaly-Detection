"""Train and evaluate the feature-based UMIL workflow.

This entry point is the adapted XD-Violence pipeline used for the final project experiments:
pre-extracted I3D features are treated as bags of temporal segments, trained
with video-level weak labels, and optionally connected to frozen CLIP text
prototypes so the model can output semantic anomaly labels as well as anomaly
scores.
"""

import argparse
import datetime
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from datasets.feature_dataset import (
    BalancedBatchSampler,
    XDFeatureDataset,
    XD_LABEL_TEXT,
    XD_TEXT_CLASS_CODES,
    build_xd_feature_lists,
)
from models.clip_text import build_text_embeddings
from models.feature_umil import FeatureUMIL
from utils.cluster import BCE, ClusterLoss, Normalize, PairEnum
from utils.logger import create_logger
from utils.tools import AverageMeter


def parse_args():
    parser = argparse.ArgumentParser("UMIL-style training on pre-extracted XD-Violence I3D features")
    parser.add_argument("--feature-root", default="data/i3d-features")
    parser.add_argument("--train-file", default="labels/XD_rgb_train_i3d.txt")
    parser.add_argument("--test-file", default="labels/XD_rgb_test_i3d.txt")
    parser.add_argument("--modality", default="RGB", choices=["RGB", "Flow"])
    parser.add_argument("--output", default="output/xd_i3d_umil")
    parser.add_argument("--results-file", default="../xd_i3d_umil_results.txt")
    parser.add_argument("--resume", default="")
    parser.add_argument("--resume-model-only", action="store_true")
    parser.add_argument("--only-test", action="store_true")
    parser.add_argument("--auto-make-lists", action="store_true", default=True)

    parser.add_argument("--feature-dim", type=int, default=1024)
    parser.add_argument("--embed-dim", type=int, default=512)
    parser.add_argument("--feature-crops", type=int, default=5)
    parser.add_argument("--num-segments", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--umil-epoch", type=int, default=35)
    parser.add_argument("--warmup-history", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-5)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--print-freq", type=int, default=20)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    parser.add_argument("--use-text-labels", action="store_true")
    parser.add_argument("--clip-pretrained", default="k400_32_8.pth")
    parser.add_argument("--semantic-prompt-template", default="a video of {}")
    parser.add_argument("--semantic-topk", type=int, default=4)

    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--cluster-threshold", type=float, default=0.8)
    parser.add_argument("--confidence-threshold", type=float, default=0.3)
    parser.add_argument("--bce-type", type=str, default="cos", choices=["cos", "RK"])
    parser.add_argument("--cosine-threshold", type=float, default=0.7)
    parser.add_argument("--topk", type=int, default=2)
    parser.add_argument("--topk-mag", type=int, default=4)
    parser.add_argument("--mag-margin", type=float, default=1.0)

    parser.add_argument("--w-mil", type=float, default=1.0)
    parser.add_argument("--w-con", type=float, default=1.0)
    parser.add_argument("--w-con1", type=float, default=1.0)
    parser.add_argument("--w-cluster", type=float, default=0.01)
    parser.add_argument("--w-compat", type=float, default=1.0)
    parser.add_argument("--w-smooth", type=float, default=0.01)
    parser.add_argument("--w-sparse", type=float, default=0.001)
    parser.add_argument("--w-mag", type=float, default=0.1)
    parser.add_argument("--w-semantic", type=float, default=0.05)
    parser.add_argument("--w-cls", type=float, default=0.0)
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_path(path, repo_root):
    path = Path(path)
    if path.is_absolute():
        return path
    return repo_root / path


def ensure_lists(args, repo_root):
    train_file = resolve_path(args.train_file, repo_root)
    test_file = resolve_path(args.test_file, repo_root)
    if args.auto_make_lists and (not train_file.exists() or not test_file.exists()):
        outputs = build_xd_feature_lists(
            args.feature_root,
            repo_root / "labels",
            modality=args.modality,
            crops=args.feature_crops,
        )
        train_file = outputs["train"]
        test_file = outputs["test"]
    return train_file, test_file


def build_loaders(args, train_file, test_file):
    """Create training, train-evaluation, and test loaders.

    Training uses balanced normal/abnormal batches and fixed-length segment
    bags.  Evaluation keeps the full temporal feature sequence for each clip.
    """
    train_data = XDFeatureDataset(
        train_file,
        args.feature_root,
        crops=args.feature_crops,
        num_segments=args.num_segments,
        split="train",
    )
    train_sampler = BalancedBatchSampler(train_data, args.batch_size, seed=args.seed)
    train_loader = DataLoader(
        train_data,
        batch_sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    train_eval_data = XDFeatureDataset(
        train_file,
        args.feature_root,
        crops=args.feature_crops,
        num_segments=args.num_segments,
        split="test",
    )
    train_eval_loader = DataLoader(
        train_eval_data,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    test_data = XDFeatureDataset(
        test_file,
        args.feature_root,
        crops=args.feature_crops,
        num_segments=args.num_segments,
        split="test",
    )
    test_loader = DataLoader(
        test_data,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_data, train_loader, train_eval_loader, test_loader


def save_checkpoint(args, output_dir, epoch, model, optimizer, optimizer_umil, best_metric, is_best, logger):
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "optimizer_umil": optimizer_umil.state_dict(),
        "best_metric": best_metric,
        "epoch": epoch,
        "args": vars(args),
    }
    if (epoch + 1) % 10 == 0:
        path = output_dir / f"ckpt_epoch_{epoch}.pth"
        logger.info(f"{path} saving......")
        torch.save(state, path)
        logger.info(f"{path} saved !!!")
    if is_best:
        path = output_dir / "best.pth"
        torch.save(state, path)
        logger.info(f"{path} saved !!!")


def load_checkpoint(path, model, optimizer=None, optimizer_umil=None, logger=None, model_only=False):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    msg = model.load_state_dict(checkpoint["model"], strict=False)
    if logger:
        logger.info(f"loaded model checkpoint: {msg}")
    if model_only:
        return 0, 0.0
    if optimizer is not None and "optimizer" in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint["optimizer"])
        except ValueError as exc:
            if logger:
                logger.info(f"skipping optimizer state because it is incompatible: {exc}")
    if optimizer_umil is not None and "optimizer_umil" in checkpoint:
        try:
            optimizer_umil.load_state_dict(checkpoint["optimizer_umil"])
        except ValueError as exc:
            if logger:
                logger.info(f"skipping UMIL optimizer state because it is incompatible: {exc}")
    return int(checkpoint.get("epoch", -1)) + 1, float(checkpoint.get("best_metric", 0.0))


def pool_semantic_logits(semantic_logits, anomaly_scores, topk):
    """Pool text-label logits from the top anomaly-scoring segments.

    XD clips can include long normal portions, so semantic labels are inferred
    from the most suspicious temporal segments rather than from a uniform
    average over the whole clip.
    """
    topk = min(int(topk), int(semantic_logits.shape[-2]))
    indices = torch.topk(anomaly_scores, topk, dim=-1).indices
    expanded = indices[..., None].expand(*indices.shape, semantic_logits.shape[-1])
    return torch.gather(semantic_logits, -2, expanded).mean(dim=-2)


def cluster_loss_from_outputs(output, logits, labels, names, seg_inds, pseudo_state, criterion, args, device):
    bz, aug_count, num_segments = logits.shape[:3]
    features = output["feature_v"].reshape(bz, aug_count, num_segments, -1)
    cluster_logits = output["y_cluster_all"].reshape(bz, aug_count, num_segments, 2)

    if pseudo_state:
        pseudo_labels = []
        mask_source = []
        for name, inds in zip(names, seg_inds):
            item = pseudo_state.get(name)
            if item is None:
                pseudo_labels.append(torch.zeros(num_segments, dtype=torch.long, device=device))
                mask_source.append(torch.zeros(num_segments, dtype=torch.bool, device=device))
                continue
            idx = inds.detach().cpu().numpy()
            pseudo_labels.append(torch.from_numpy(item["label"][idx]).long().to(device))
            mask_source.append(torch.from_numpy(item["mask"][idx]).bool().to(device))
        pseudo_labels_source = torch.stack(pseudo_labels, dim=0)
        mask_source = torch.stack(mask_source, dim=0)
    else:
        with torch.no_grad():
            pseudo_labels_source = torch.argmax(F.softmax(logits[:, 0], dim=-1), dim=-1)
            mask_source = torch.zeros_like(pseudo_labels_source, dtype=torch.bool)

    if (~mask_source).sum() <= 2:
        return torch.zeros((), device=device)

    normalizer = Normalize(2)
    inputs = {
        "x1": features[:, 0].reshape(-1, features.shape[-1]),
        "x1_norm": normalizer(features[:, 0].reshape(-1, features.shape[-1])),
        "preds1_u": cluster_logits[:, 0].reshape(-1, 2),
        "x2": features[:, 1].reshape(-1, features.shape[-1]),
        "x2_norm": normalizer(features[:, 1].reshape(-1, features.shape[-1])),
        "preds2_u": cluster_logits[:, 1].reshape(-1, 2),
        "labels": pseudo_labels_source.reshape(-1),
        "labels_": labels,
        "mask": mask_source.reshape(-1),
    }
    loss, _ = criterion.compute_losses(inputs)
    return loss


def rtfm_magnitude_loss(output, labels, args, device):
    """RTFM-style magnitude separation between normal and abnormal bags."""
    features = output["feature_v"]
    bz = labels.shape[0]
    features = features.reshape(bz, 2, args.num_segments, -1)[:, 0]
    magnitudes = torch.norm(features, p=2, dim=-1)
    normal = magnitudes[labels == 0]
    abnormal = magnitudes[labels > 0]
    if normal.numel() == 0 or abnormal.numel() == 0:
        return torch.zeros((), device=device)
    topk = min(args.topk_mag, magnitudes.shape[1])
    normal_top = torch.topk(normal, topk, dim=1).values.mean()
    abnormal_top = torch.topk(abnormal, topk, dim=1).values.mean()
    return F.relu(args.mag_margin + normal_top - abnormal_top)


def train_mil_epoch(epoch, model, loader, optimizer, criterion, pseudo_state, args, device, logger, text_embeddings=None):
    """Run one weakly supervised MIL epoch.

    The loss combines video-level MIL, max-min margin, weak/strong consistency,
    cluster refinement, smoothness/sparsity regularization, RTFM magnitude
    separation, and optional CLIP-text semantic supervision.
    """
    model.train()
    loader.batch_sampler.set_epoch(epoch)
    meters = {name: AverageMeter() for name in ["tot", "mil", "mar", "con", "cluster", "smooth", "sparse", "mag", "sem"]}
    batch_time = AverageMeter()
    start = time.time()
    end = time.time()

    for idx, batch in enumerate(loader):
        if args.max_train_batches and idx >= args.max_train_batches:
            break
        features = batch["features"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        semantic_targets = batch["semantic_target"].to(device, non_blocking=True)
        seg_inds = batch["seg_inds"].to(device, non_blocking=True)
        names = list(batch["name"])

        bz, aug_count, num_segments, feat_dim = features.shape
        output = model(features.reshape(bz * aug_count, num_segments, feat_dim), text_embeddings=text_embeddings)
        logits = output["y"].reshape(bz, aug_count, num_segments, 2)
        cluster_logits = output["y_cluster_all"].reshape(bz, aug_count, num_segments, 2)
        scores = F.softmax(logits, dim=-1)
        scores_alt = F.softmax(cluster_logits, dim=-1)

        bag_logits = logits.reshape(bz * aug_count, num_segments, 2)
        bag_scores = F.softmax(bag_logits, dim=-1)
        bag_labels = labels[:, None].repeat(1, aug_count).reshape(-1)
        # Weak supervision: only the video label is known, so the highest
        # anomaly-scoring segment represents the bag for the MIL objective.
        max_ind = torch.max(bag_scores[:, :, 1], dim=-1).indices
        logits_video = torch.gather(bag_logits, 1, max_ind[:, None, None].repeat(1, 1, 2)).squeeze(1)
        max_prob = torch.gather(bag_scores, 1, max_ind[:, None, None].repeat(1, 1, 2)).squeeze(1).max(dim=-1).values
        loss_mil = (F.cross_entropy(logits_video, bag_labels, reduction="none") * max_prob).mean()

        margin_video = bag_scores[:, :, 1].max(dim=-1).values - bag_scores[:, :, 1].min(dim=-1).values
        loss_mar = (F.binary_cross_entropy(margin_video, bag_labels.float(), reduction="none") * max_prob).mean()

        weak_conf, weak_pseudo = torch.max(scores[:, 0], dim=-1)
        strong_logits = logits[:, 1].reshape(-1, 2)
        strong_targets = weak_pseudo.reshape(-1)
        strong_mask = weak_conf.reshape(-1).ge(args.threshold).float().detach()
        loss_con = (F.cross_entropy(strong_logits, strong_targets, reduction="none") * strong_mask).mean()

        weak_conf_alt, weak_pseudo_alt = torch.max(scores_alt[:, 0], dim=-1)
        strong_logits_alt = cluster_logits[:, 1].reshape(-1, 2)
        strong_targets_alt = weak_pseudo_alt.reshape(-1)
        strong_mask_alt = weak_conf_alt.reshape(-1).ge(args.cluster_threshold).float().detach()
        loss_con_alt = (F.cross_entropy(strong_logits_alt, strong_targets_alt, reduction="none") * strong_mask_alt).mean()

        loss_cluster = cluster_loss_from_outputs(output, logits, labels, names, seg_inds, pseudo_state, criterion, args, device)
        scores_all = scores + args.w_cls * scores_alt
        loss_smooth = (scores_all[:, :, 1:, 1] - scores_all[:, :, :-1, 1]).pow(2).sum(dim=-1).mean()
        loss_sparse = scores_all[:, :, :, 1].sum(dim=-1).mean()
        loss_mag = rtfm_magnitude_loss(output, labels, args, device)
        loss_semantic = torch.zeros((), device=device)
        if text_embeddings is not None and "semantic_logits" in output and args.w_semantic > 0:
            semantic_logits = output["semantic_logits"].reshape(bz, aug_count, num_segments, -1)
            # Pool text-label evidence from the most anomalous segments instead
            # of averaging over long normal portions of the clip.
            semantic_video_logits = pool_semantic_logits(
                semantic_logits,
                scores[:, :, :, 1].detach(),
                args.semantic_topk,
            )
            semantic_targets_aug = semantic_targets[:, None, :].expand(-1, aug_count, -1)
            loss_semantic = F.binary_cross_entropy_with_logits(
                semantic_video_logits.reshape(bz * aug_count, -1),
                semantic_targets_aug.reshape(bz * aug_count, -1),
            )

        total_loss = (
            (loss_mil + loss_mar) * args.w_mil
            + (loss_con + loss_con_alt) * args.w_con
            + loss_cluster * args.w_cluster
            + loss_smooth * args.w_smooth
            + loss_sparse * args.w_sparse
            + loss_mag * args.w_mag
            + loss_semantic * args.w_semantic
        )

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()
        values = {
            "tot": total_loss,
            "mil": loss_mil,
            "mar": loss_mar,
            "con": loss_con + loss_con_alt,
            "cluster": loss_cluster,
            "smooth": loss_smooth,
            "sparse": loss_sparse,
            "mag": loss_mag,
            "sem": loss_semantic,
        }
        for key, value in values.items():
            meters[key].update(float(value.detach().cpu()), labels.shape[0])

        if idx % args.print_freq == 0:
            eta = datetime.timedelta(seconds=int(batch_time.avg * (len(loader) - idx)))
            logger.info(
                f"MIL: [{epoch}/{args.epochs}][{idx}/{len(loader)}] "
                f"eta {eta} tot {meters['tot'].val:.4f} ({meters['tot'].avg:.4f}) "
                f"mil {meters['mil'].val:.4f} mag {meters['mag'].val:.4f} "
                f"cluster {meters['cluster'].val:.4f} sem {meters['sem'].val:.4f}"
            )

    logger.info(f"EPOCH {epoch} MIL training takes {datetime.timedelta(seconds=int(time.time() - start))}")


def train_umil_epoch(epoch, model, loader, optimizer, criterion, pseudo_state, args, device, logger):
    if not pseudo_state:
        logger.info("Skipping UMIL refinement because pseudo labels are not available yet")
        return
    model.train()
    loader.batch_sampler.set_epoch(epoch)
    normalizer = Normalize(2)
    bce = BCE()
    meters = {name: AverageMeter() for name in ["tot", "cluster", "compat"]}
    start = time.time()

    for idx, batch in enumerate(loader):
        if args.max_train_batches and idx >= args.max_train_batches:
            break
        features = batch["features"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        if labels.sum() == 0:
            continue
        seg_inds = batch["seg_inds"].to(device, non_blocking=True)
        names = list(batch["name"])
        bz, aug_count, num_segments, feat_dim = features.shape

        output = model(features.reshape(bz * aug_count, num_segments, feat_dim))
        logits = output["y"].reshape(bz, aug_count, num_segments, 2)
        feature_v = output["feature_v"].reshape(bz, aug_count, num_segments, -1)
        cluster_logits = output["y_cluster_all_nograd"].reshape(bz, aug_count, num_segments, 2)

        pseudo_labels = []
        mask_source = []
        for name, inds in zip(names, seg_inds):
            item = pseudo_state.get(name)
            if item is None:
                pseudo_labels.append(torch.zeros(num_segments, dtype=torch.long, device=device))
                mask_source.append(torch.zeros(num_segments, dtype=torch.bool, device=device))
            else:
                idx_np = inds.detach().cpu().numpy()
                pseudo_labels.append(torch.from_numpy(item["label"][idx_np]).long().to(device))
                mask_source.append(torch.from_numpy(item["mask"][idx_np]).bool().to(device))
        pseudo_labels = torch.stack(pseudo_labels, dim=0)
        mask_source = torch.stack(mask_source, dim=0)
        mask_target = ~mask_source
        if mask_target.sum() <= 2:
            continue

        inputs = {
            "x1": feature_v[:, 0].reshape(-1, feature_v.shape[-1]),
            "x1_norm": normalizer(feature_v[:, 0].reshape(-1, feature_v.shape[-1])),
            "preds1_u": cluster_logits[:, 0].reshape(-1, 2),
            "x2": feature_v[:, 1].reshape(-1, feature_v.shape[-1]),
            "x2_norm": normalizer(feature_v[:, 1].reshape(-1, feature_v.shape[-1])),
            "preds2_u": cluster_logits[:, 1].reshape(-1, 2),
            "labels": pseudo_labels.reshape(-1),
            "labels_": labels,
            "mask": mask_source.reshape(-1),
        }
        loss_cluster, sim_matrix = criterion.compute_losses(inputs)

        probs = F.softmax(logits, dim=-1)
        pairs1, _ = PairEnum(probs[:, 0][mask_target].reshape(-1, 2))
        _, pairs2 = PairEnum(probs[:, 1][mask_target].reshape(-1, 2))
        loss_compat = bce(pairs1, pairs2, sim_matrix)
        total_loss = loss_cluster + loss_compat * args.w_compat

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        meters["tot"].update(float(total_loss.detach().cpu()), labels.shape[0])
        meters["cluster"].update(float(loss_cluster.detach().cpu()), labels.shape[0])
        meters["compat"].update(float(loss_compat.detach().cpu()), labels.shape[0])
        if idx % args.print_freq == 0:
            logger.info(
                f"UMIL: [{epoch}/{args.epochs}][{idx}/{len(loader)}] "
                f"tot {meters['tot'].val:.4f} ({meters['tot'].avg:.4f}) "
                f"cluster {meters['cluster'].val:.4f} compat {meters['compat'].val:.4f}"
            )

    logger.info(f"EPOCH {epoch} UMIL refinement takes {datetime.timedelta(seconds=int(time.time() - start))}")


@torch.no_grad()
def validate_features(loader, model, args, device, out_path, logger, split_name, text_embeddings=None, text_class_names=None):
    """Evaluate anomaly scores and optional semantic text-label predictions."""
    model.eval()
    y_true = []
    y_score = []
    scores_dict = {"prd": {}, "cls": {}, "label": {}}
    if text_embeddings is not None:
        scores_dict.update(
            {
                "semantic": {},
                "semantic_video": {},
                "semantic_target": {},
                "label_code": {},
                "text_label": {},
                "pred_text_label": {},
                "text_classes": list(text_class_names),
            }
        )
    semantic_true = []
    semantic_score = []

    for idx, batch in enumerate(loader):
        if args.max_eval_batches and idx >= args.max_eval_batches:
            break
        features = batch["features"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        semantic_targets = batch["semantic_target"].to(device, non_blocking=True)
        names = list(batch["name"])
        label_codes = list(batch.get("label_code", [""] * len(names)))
        text_labels = list(batch.get("text_labels", [""] * len(names)))
        if features.ndim == 4:
            features = features[:, 0]
        output = model(features, text_embeddings=text_embeddings)
        prd = F.softmax(output["y"], dim=-1)
        cls = F.softmax(output["y_cluster_all"], dim=-1)
        score = prd[:, :, 1] + args.w_cls * cls[:, :, 1]
        semantic_probs = None
        semantic_video_probs = None
        if text_embeddings is not None and "semantic_logits" in output:
            semantic_probs = torch.sigmoid(output["semantic_logits"])
            semantic_video_logits = pool_semantic_logits(output["semantic_logits"], score.detach(), args.semantic_topk)
            semantic_video_probs = torch.sigmoid(semantic_video_logits)

        for bidx, name in enumerate(names):
            item_score = score[bidx].detach().cpu().numpy()
            item_label = int(labels[bidx].detach().cpu())
            y_true.extend([item_label] * len(item_score))
            y_score.extend(item_score.tolist())
            scores_dict["prd"][name] = prd[bidx].detach().cpu().numpy()
            scores_dict["cls"][name] = cls[bidx].detach().cpu().numpy()
            scores_dict["label"][name] = item_label
            if semantic_probs is not None:
                item_semantic = semantic_probs[bidx].detach().cpu().numpy()
                item_video_semantic = semantic_video_probs[bidx].detach().cpu().numpy()
                item_target = semantic_targets[bidx].detach().cpu().numpy()
                semantic_true.append(item_target)
                semantic_score.append(item_video_semantic)
                top_index = int(item_video_semantic.argmax())
                scores_dict["semantic"][name] = item_semantic
                scores_dict["semantic_video"][name] = item_video_semantic
                scores_dict["semantic_target"][name] = item_target
                scores_dict["label_code"][name] = label_codes[bidx]
                scores_dict["text_label"][name] = text_labels[bidx]
                scores_dict["pred_text_label"][name] = text_class_names[top_index]

        if idx % 500 == 0 and idx > 0:
            logger.info(f"{split_name}: [{idx}/{len(loader)}]")

    y_true_np = np.asarray(y_true)
    y_score_np = np.asarray(y_score)
    if len(np.unique(y_true_np)) > 1:
        ap = float(average_precision_score(y_true_np, y_score_np))
        auc = float(roc_auc_score(y_true_np, y_score_np))
    else:
        ap = float("nan")
        auc = float("nan")
    scores_dict["metric"] = {"ap": ap, "auc": auc}
    if semantic_true:
        semantic_true_np = np.stack(semantic_true, axis=0)
        semantic_score_np = np.stack(semantic_score, axis=0)
        semantic_aps = []
        for class_idx in range(semantic_true_np.shape[1]):
            if len(np.unique(semantic_true_np[:, class_idx])) > 1:
                semantic_aps.append(average_precision_score(semantic_true_np[:, class_idx], semantic_score_np[:, class_idx]))
        top1_correct = []
        # Multi-label clips are counted correct if the top predicted text class
        # matches any positive filename label.
        for target, pred in zip(semantic_true_np, semantic_score_np):
            positives = set(np.flatnonzero(target > 0.5).tolist())
            top1_correct.append(int(int(pred.argmax()) in positives))
        semantic_map = float(np.mean(semantic_aps)) if semantic_aps else float("nan")
        semantic_top1 = float(np.mean(top1_correct)) if top1_correct else float("nan")
        scores_dict["metric"].update({"semantic_map": semantic_map, "semantic_top1": semantic_top1})

    with open(out_path, "wb") as fout:
        pickle.dump(scores_dict, fout)
    logger.info(f"{split_name} AP/AUC: {ap:.4f}/{auc:.4f}")
    if "semantic_map" in scores_dict["metric"]:
        logger.info(
            f"{split_name} semantic mAP/top1: "
            f"{scores_dict['metric']['semantic_map']:.4f}/{scores_dict['metric']['semantic_top1']:.4f}"
        )
    logger.info(f"writing results to {out_path}")
    return scores_dict, ap, auc


def build_pseudo_state(history, logger, confidence_threshold):
    """Build UMIL pseudo labels from historical segment-score uncertainty."""
    pseudo_state = {}
    normal_vars = []
    abnormal_vars = []

    for name, records in history.items():
        label = records["label"]
        stack = np.stack(records["scores"], axis=0)
        mean_scores = stack.mean(axis=0)
        pseudo = mean_scores.argmax(axis=-1).astype(np.int64)
        var = stack[:, :, 1].var(axis=0)
        if label == 0:
            continue
        normal_vars.extend(var[pseudo == 0].tolist())
        abnormal_vars.extend(var[pseudo == 1].tolist())

    normal_threshold = np.percentile(normal_vars, confidence_threshold * 100.0) if normal_vars else np.inf
    abnormal_threshold = np.percentile(abnormal_vars, confidence_threshold * 100.0) if abnormal_vars else np.inf

    for name, records in history.items():
        label = records["label"]
        stack = np.stack(records["scores"], axis=0)
        mean_scores = stack.mean(axis=0)
        pseudo = mean_scores.argmax(axis=-1).astype(np.int64)
        var = stack[:, :, 1].var(axis=0)
        if label == 0:
            mask = np.ones_like(var, dtype=bool)
            pseudo = np.zeros_like(pseudo)
        else:
            mask = ((pseudo == 0) & (var < normal_threshold)) | ((pseudo == 1) & (var < abnormal_threshold))
        pseudo_state[name] = {"label": pseudo, "mask": mask}

    logger.info(
        f"Built pseudo labels for {len(pseudo_state)} videos "
        f"(normal_var_thr={normal_threshold:.6f}, abnormal_var_thr={abnormal_threshold:.6f})"
    )
    return pseudo_state


def write_summary(results_file, lines):
    results_file.parent.mkdir(parents=True, exist_ok=True)
    with results_file.open("a") as fout:
        fout.write("\n".join(lines).rstrip() + "\n")


def main():
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    output_dir = resolve_path(args.output, repo_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_file = resolve_path(args.results_file, repo_root)
    set_seed(args.seed)

    logger = create_logger(str(output_dir), dist_rank=0, name="feature_umil")
    train_file, test_file = ensure_lists(args, repo_root)
    logger.info(f"feature root: {args.feature_root}")
    logger.info(f"train file: {train_file}")
    logger.info(f"test file: {test_file}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data, train_loader, train_eval_loader, test_loader = build_loaders(args, train_file, test_file)
    logger.info(
        f"train videos: {len(train_data)} "
        f"(normal={len(train_data.normal_indices)}, abnormal={len(train_data.abnormal_indices)})"
    )

    model = FeatureUMIL(args.feature_dim, args.embed_dim, dropout=args.dropout).to(device)
    criterion = ClusterLoss(2, args.bce_type, args.cosine_threshold, args.topk)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))
    optimizer_umil = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.5, weight_decay=args.weight_decay, betas=(0.9, 0.98))
    text_class_names = [XD_LABEL_TEXT[code] for code in XD_TEXT_CLASS_CODES]
    text_embeddings = None
    if args.use_text_labels:
        clip_pretrained = resolve_path(args.clip_pretrained, repo_root)
        logger.info(f"building frozen CLIP text embeddings from: {clip_pretrained}")
        logger.info(f"text classes: {text_class_names}")
        text_embeddings = build_text_embeddings(
            clip_pretrained,
            text_class_names,
            device,
            prompt_template=args.semantic_prompt_template,
        )
        if text_embeddings.shape[-1] != args.embed_dim:
            raise ValueError(
                f"CLIP text embedding dim {text_embeddings.shape[-1]} does not match "
                f"FeatureUMIL embed dim {args.embed_dim}"
            )

    start_epoch = 0
    best_ap = 0.0
    if args.resume:
        start_epoch, best_ap = load_checkpoint(
            args.resume,
            model,
            optimizer,
            optimizer_umil,
            logger,
            model_only=args.resume_model_only,
        )

    if args.only_test:
        out_path = output_dir / "xd_i3d_test_scores.pkl"
        _, ap, auc = validate_features(
            test_loader,
            model,
            args,
            device,
            out_path,
            logger,
            "test",
            text_embeddings=text_embeddings,
            text_class_names=text_class_names,
        )
        write_summary(results_file, [f"only-test AP/AUC: {ap:.4f}/{auc:.4f}", f"checkpoint: {args.resume}"])
        return

    history = {}
    pseudo_state = None
    for epoch in range(start_epoch, args.epochs):
        train_mil_epoch(
            epoch,
            model,
            train_loader,
            optimizer,
            criterion,
            pseudo_state,
            args,
            device,
            logger,
            text_embeddings=text_embeddings,
        )

        if epoch >= max(0, args.umil_epoch - args.warmup_history):
            train_out = output_dir / f"train_data_{epoch}.pkl"
            train_scores, _, _ = validate_features(
                train_eval_loader,
                model,
                args,
                device,
                train_out,
                logger,
                "train",
                text_embeddings=text_embeddings,
                text_class_names=text_class_names,
            )
            for name, scores in train_scores["prd"].items():
                history.setdefault(name, {"scores": [], "label": train_scores["label"][name]})
                history[name]["scores"].append(scores)
            if len(next(iter(history.values()))["scores"]) > 1:
                # Prediction variance over recent epochs is used as the
                # uncertainty signal for UMIL pseudo-label selection.
                pseudo_state = build_pseudo_state(history, logger, args.confidence_threshold)

        val_out = output_dir / f"mil_epoch_{epoch}.pkl"
        _, ap, auc = validate_features(
            test_loader,
            model,
            args,
            device,
            val_out,
            logger,
            "test",
            text_embeddings=text_embeddings,
            text_class_names=text_class_names,
        )
        is_best = ap > best_ap
        best_ap = max(best_ap, ap)
        logger.info(f"AP/AUC of MIL on epoch {epoch}: {ap:.4f}/{auc:.4f}")
        logger.info(f"Max AP epoch {epoch}: {best_ap:.4f}")
        save_checkpoint(args, output_dir, epoch, model, optimizer, optimizer_umil, best_ap, is_best, logger)

        if epoch >= args.umil_epoch:
            train_umil_epoch(epoch, model, train_loader, optimizer_umil, criterion, pseudo_state, args, device, logger)
            umil_out = output_dir / f"umil_epoch_{epoch}.pkl"
            _, ap_u, auc_u = validate_features(
                test_loader,
                model,
                args,
                device,
                umil_out,
                logger,
                "test",
                text_embeddings=text_embeddings,
                text_class_names=text_class_names,
            )
            is_best = ap_u > best_ap
            best_ap = max(best_ap, ap_u)
            logger.info(f"AP/AUC of UMIL on epoch {epoch}: {ap_u:.4f}/{auc_u:.4f}")
            logger.info(f"Max AP epoch {epoch}: {best_ap:.4f}")
            save_checkpoint(args, output_dir, epoch, model, optimizer, optimizer_umil, best_ap, is_best, logger)

    write_summary(
        results_file,
        [
            f"XD I3D feature UMIL run completed at {datetime.datetime.now().isoformat(timespec='seconds')}",
            f"output: {output_dir}",
            f"best AP: {best_ap:.4f}",
            f"best checkpoint: {output_dir / 'best.pth'}",
            f"text labels: {'enabled' if args.use_text_labels else 'disabled'}",
        ],
    )


if __name__ == "__main__":
    main()
