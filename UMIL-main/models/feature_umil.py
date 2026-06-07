"""Feature-based UMIL model for XD-Violence I3D inputs.

The original UMIL code consumes RGB frames through X-CLIP.  This module keeps
the weakly supervised UMIL output contract but replaces the frame backbone with
a compact temporal network over pre-extracted I3D feature vectors.
"""

import torch
from torch import nn
import torch.nn.functional as F


class TemporalAggregator(nn.Module):
    """Multi-scale temporal context block for segment-level I3D features.

    Input and output use ``[batch, temporal_steps, embed_dim]``.  Internally the
    tensor is transposed for Conv1D branches with different dilation rates, so
    each segment can see both nearby and wider temporal context.
    """

    def __init__(self, embed_dim, dropout=0.3):
        super().__init__()
        self.branch1 = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1, dilation=1)
        self.branch2 = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=2, dilation=2)
        self.branch3 = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=4, dilation=4)
        self.fuse = nn.Conv1d(embed_dim * 3, embed_dim, kernel_size=1)
        self.norm = nn.BatchNorm1d(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        x = x.transpose(1, 2)
        out = torch.cat(
            [
                F.gelu(self.branch1(x)),
                F.gelu(self.branch2(x)),
                F.gelu(self.branch3(x)),
            ],
            dim=1,
        )
        out = self.dropout(F.gelu(self.norm(self.fuse(out))))
        out = out.transpose(1, 2)
        return out + residual


class FeatureUMIL(nn.Module):
    """UMIL-compatible temporal model for pre-extracted I3D features.

    Required outputs match the original training loop:
    ``y`` for anomaly logits, ``y_cluster_all`` for the auxiliary cluster head,
    and ``feature_v`` for UMIL refinement losses.  When CLIP text embeddings are
    supplied, the model also returns per-segment semantic logits.
    """

    def __init__(self, input_dim=1024, embed_dim=512, dropout=0.3):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.input_proj = nn.Linear(input_dim, embed_dim)
        self.temporal = TemporalAggregator(embed_dim, dropout=dropout)
        self.feature_norm = nn.LayerNorm(embed_dim)
        # Projects learned visual segment features into the frozen CLIP text
        # embedding space used by the semantic label branch.
        self.semantic_proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
        )
        self.semantic_logit_scale = nn.Parameter(torch.ones([]))
        self.anomaly_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, 2),
        )
        self.cluster_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, 2),
        )
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, features, text_embeddings=None):
        """Run segment scoring.

        Args:
            features: Tensor of shape ``[batch, temporal_steps, input_dim]``.
            text_embeddings: Optional frozen CLIP class prototypes with shape
                ``[num_text_classes, embed_dim]``.
        """
        x = self.input_norm(features)
        x = F.gelu(self.input_proj(x))
        x = self.temporal(x)
        x = self.feature_norm(x)

        logits = self.anomaly_head(x)
        cluster_logits = self.cluster_head(x)
        outputs = {
            "y": logits,
            "y_cluster_all": cluster_logits,
            "feature_v": x,
        }
        if text_embeddings is not None:
            semantic_feature = self.semantic_proj(x)
            semantic_feature = F.normalize(semantic_feature, dim=-1)
            text_embeddings = F.normalize(text_embeddings, dim=-1)
            # Cosine similarities against text prototypes become per-segment
            # semantic logits for Normal/Fighting/Shooting/etc.
            outputs["semantic_logits"] = self.semantic_logit_scale.exp() * torch.einsum(
                "bnd,kd->bnk",
                semantic_feature,
                text_embeddings,
            )
        if self.training:
            outputs["y_cluster_all_nograd"] = self.cluster_head(x.detach())
        return outputs
