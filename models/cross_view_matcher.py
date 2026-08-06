import torch
import torch.nn as nn
import torch.nn.functional as F

from models.modules import DeepResBlockDesc

_DEFAULT_BLOCK_DIMS = (512, 256, 128, 64)

class ConvNeXtTailBlock(nn.Module):
    """A ConvNeXt-B-style block for already-semantic dense descriptor grids."""

    def __init__(self, dim, circular_padding=False, layer_scale_init=1e-6):
        super().__init__()
        self.circular_padding = circular_padding
        # Padding is explicit in forward so a ground tail can switch between
        # 360-degree and cropped-FoV inputs without changing convolution weights.
        self.depthwise = nn.Conv2d(dim, dim, kernel_size=7, groups=dim, padding=0)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pointwise_1 = nn.Linear(dim, 4 * dim)
        self.activation = nn.GELU()
        self.pointwise_2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(dim))

    def forward(self, x, circular_padding=None):
        residual = x
        circular_padding = self.circular_padding if circular_padding is None else circular_padding
        if circular_padding:
            # A panorama wraps only in azimuth (width), not over/under the poles.
            x = F.pad(x, (3, 3, 0, 0), mode='circular')
            x = F.pad(x, (0, 0, 3, 3))
        else:
            x = F.pad(x, (3, 3, 3, 3))
        x = self.depthwise(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.pointwise_2(self.activation(self.pointwise_1(x)))
        x = (self.gamma * x).permute(0, 3, 1, 2)
        return residual + x


class ConvNeXtRetrievalTail(nn.Module):
    """Aggregate Loc2's localization-supervised patch descriptors globally."""

    def __init__(self, in_dim, tail_dim=512, output_dim=512, blocks=4, circular_padding=False):
        super().__init__()
        self.input_projection = nn.Conv2d(in_dim, tail_dim, kernel_size=1)
        self.blocks = nn.ModuleList([
            ConvNeXtTailBlock(tail_dim, circular_padding=circular_padding) for _ in range(blocks)
        ])
        self.norm = nn.LayerNorm(tail_dim, eps=1e-6)
        self.projection = nn.Linear(tail_dim, output_dim)

    def forward(self, descriptors, circular_padding=None):
        x = self.input_projection(descriptors)
        for block in self.blocks:
            x = block(x, circular_padding=circular_padding)
        x = x.mean(dim=(-2, -1))
        x = self.projection(self.norm(x))
        return F.normalize(x, dim=-1)


class CrossViewMatcher(nn.Module):

    def __init__(
        self,
        device,
        sat_bev_res,
        temperature=0.1,
        embed_dim=1024,
        desc_dim=128,
        retrieval_dim=512,
        retrieval_tail_dim=512,
        retrieval_tail_blocks=4,
        retrieval_active=False,
        num_aggregation_tokens=8,
    ):
        super().__init__()
        self.device = device
        self.temperature = temperature
        self.embed_dim = embed_dim
        self.sat_bev_res = sat_bev_res
        self.retrieval_logit_scale = nn.Parameter(torch.tensor(float(torch.log(torch.tensor(1 / 0.07)))) )
        self.retrieval_active = retrieval_active

        self.dustbin_score = nn.Parameter(torch.tensor(1.0))
        self.grd_projector = DeepResBlockDesc(
            True,
            last_dim=desc_dim,
            in_channels=embed_dim,
            block_dims=_DEFAULT_BLOCK_DIMS,
            add_posEnc=True,
            norm_desc=True,
            num_aggregation_tokens=num_aggregation_tokens if retrieval_active else 0,
        )
        self.sat_projector = DeepResBlockDesc(
            True,
            last_dim=desc_dim,
            in_channels=embed_dim,
            block_dims=_DEFAULT_BLOCK_DIMS,
            add_posEnc=False,
            norm_desc=True,
            num_aggregation_tokens=num_aggregation_tokens if retrieval_active else 0,
        )
        self.grd_retrieval_tail = ConvNeXtRetrievalTail(
            desc_dim, retrieval_tail_dim, retrieval_dim, retrieval_tail_blocks, circular_padding=True
        )
        self.sat_retrieval_tail = ConvNeXtRetrievalTail(
            desc_dim, retrieval_tail_dim, retrieval_dim, retrieval_tail_blocks, circular_padding=False
        )

    def encode_global_descriptors(self, grd_feature, sat_feature, ground_geometry=None):
        """ImAge-style global descriptors from the projection-head transformers."""
        if not self.retrieval_active:
            raise RuntimeError('Retrieval descriptors requested while retrieval is disabled.')
        _, grd_global = self.grd_projector(grd_feature, return_global=True)
        sat_feature_bev = F.interpolate(
            sat_feature, (self.sat_bev_res, self.sat_bev_res), mode='bilinear', align_corners=False
        )
        _, sat_global = self.sat_projector(sat_feature_bev, return_global=True)
        return grd_global, sat_global

    def encode_satellite_global_descriptor(self, sat_feature):
        if not self.retrieval_active:
            raise RuntimeError('Retrieval descriptors requested while retrieval is disabled.')
        sat_feature_bev = F.interpolate(
            sat_feature, (self.sat_bev_res, self.sat_bev_res), mode='bilinear', align_corners=False
        )
        return self.sat_projector(sat_feature_bev, return_global=True)[1]

    @torch.no_grad()
    def initialize_aggregation_tokens(self, ground_features, satellite_features, iterations=100):
        """L2-normalized k-means initialization, following ImAge's token init."""
        if not self.retrieval_active:
            return
        for projector, features in ((self.grd_projector, ground_features), (self.sat_projector, satellite_features)):
            tokens = projector.patch_tokens_for_initialization(features)
            tokens = F.normalize(tokens.reshape(-1, tokens.shape[-1]), dim=-1)
            k = projector.num_aggregation_tokens
            if tokens.shape[0] < k:
                raise ValueError('Not enough patch tokens to initialize aggregation tokens.')
            centers = tokens[torch.randperm(tokens.shape[0], device=tokens.device)[:k]].clone()
            for _ in range(iterations):
                assignments = (tokens @ centers.T).argmax(dim=1)
                centers = F.normalize(torch.stack([
                    tokens[assignments == index].mean(dim=0) if (assignments == index).any() else centers[index]
                    for index in range(k)
                ]), dim=-1)
            projector.aggregation_tokens.copy_(centers.unsqueeze(0))

    def forward(self, grd_feature, sat_feature, mask, return_global=False):
        """Return dense matching scores and, optionally, shared global descriptors."""
        if return_global:
            grd_dense, grd_global = self.grd_projector(grd_feature, return_global=True)
        else:
            grd_dense, grd_global = self.grd_projector(grd_feature), None
        grd_desc = grd_dense.flatten(2)

        sat_feature_bev = F.interpolate(
            sat_feature,
            (self.sat_bev_res, self.sat_bev_res),
            mode="bilinear",
            align_corners=False,
        )
        if return_global:
            sat_dense, sat_global = self.sat_projector(sat_feature_bev, return_global=True)
        else:
            sat_dense, sat_global = self.sat_projector(sat_feature_bev), None
        sat_desc = sat_dense.flatten(2)

        matching_score_original = (
            torch.matmul(sat_desc.transpose(1, 2).contiguous(), grd_desc)
            / self.temperature
        )
        matching_score_original = matching_score_original.masked_fill(
            ~mask.unsqueeze(1), float("-inf")
        )

        batch_size, num_sat, num_grd = matching_score_original.shape
        sat_dustbin = self.dustbin_score.expand(batch_size, num_sat, 1)
        grd_dustbin = self.dustbin_score.expand(batch_size, 1, num_grd)
        dustbin_corner = self.dustbin_score.expand(batch_size, 1, 1)

        couplings = torch.cat(
            [
                torch.cat([matching_score_original, sat_dustbin], dim=-1),
                torch.cat([grd_dustbin, dustbin_corner], dim=-1),
            ],
            dim=1,
        )
        couplings = F.softmax(couplings, dim=1) * F.softmax(couplings, dim=2)
        matching_score = couplings[:, :-1, :-1]

        if return_global:
            return matching_score, matching_score_original, (grd_global, sat_global)
        return matching_score, matching_score_original
