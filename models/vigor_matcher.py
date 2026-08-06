from models.cross_view_matcher import CrossViewMatcher

class VigorCrossViewMatcher(CrossViewMatcher):
    def __init__(self, device, sat_bev_res, temperature=0.1, embed_dim=1024, desc_dim=128,
                 retrieval_dim=512, retrieval_tail_dim=512, retrieval_tail_blocks=4,
                 retrieval_active=False, num_aggregation_tokens=8):
        super().__init__(
            device=device,
            sat_bev_res=sat_bev_res,
            temperature=temperature,
            embed_dim=embed_dim,
            desc_dim=desc_dim,
            retrieval_dim=retrieval_dim,
            retrieval_tail_dim=retrieval_tail_dim,
            retrieval_tail_blocks=retrieval_tail_blocks,
            retrieval_active=retrieval_active,
            num_aggregation_tokens=num_aggregation_tokens,
        )
