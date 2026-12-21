"""Configuration dataclasses for Next-User Retrieval experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass
class DataConfig:
    num_users: int = 4096
    num_train_items: int = 20000
    num_val_items: int = 2500
    num_test_items: int = 4000
    seq_len: int = 12
    latent_dim: int = 64
    user_feat_dim: int = 64
    content_dense_dim: int = 32
    num_categories: int = 32
    num_subcategories: int = 128
    num_tags: int = 256
    tags_per_item: int = 4
    num_creator_tiers: int = 8
    num_duration_buckets: int = 8
    num_exposed_negatives: int = 8
    hard_neg_ratio: float = 0.65
    # Controls cold-start observability vs dynamic audience evolution
    prefix_signal_weight: float = 0.72
    nuance_weight: float = 0.42
    drift_strength: float = 0.55
    momentum_feedback_weight: float = 0.25
    sampling_temp: float = 0.14
    content_noise_std: float = 0.18
    user_feat_noise_std: float = 0.08
    data_seed: int = 2026


@dataclass
class ModelConfig:
    d_model: int = 256
    n_heads: int = 8
    n_enc_layers: int = 3
    n_dec_layers: int = 4
    d_ff: int = 1024
    dropout: float = 0.1
    user_emb_dim: int = 128
    use_prefix: bool = True
    use_seq_uid: bool = True
    use_seq_uid_table: bool = True
    causal_mask: bool = True
    stop_grad: bool = True
    ema_decay: float = 0.995
    use_ema_target: bool = False  # Direct stop-grad on target branch by default
    # Track D: Engagement-Aware / Value-Weighted NUR (short-drama IAA alignment)
    use_engagement_tier: bool = False
    num_engagement_tiers: int = 3


@dataclass
class LossConfig:
    lambda_infonce: float = 1.0
    lambda_bce: float = 0.5
    lambda_uid_reg: float = 0.6
    infonce_temp: float = 0.07
    num_inbatch_neg_cap: int = 1024
    all_gather_negatives: bool = True
    bce_pos_weight: float = 2.0
    # Track D: Value-weighted retrieval & high-value engagement auxiliary head
    use_value_weights: bool = False
    lambda_value_head: float = 0.0


@dataclass
class TrainConfig:
    epochs: int = 25
    batch_size: int = 256
    eval_batch_size: int = 256
    lr: float = 8e-4
    weight_decay: float = 1e-2
    warmup_ratio: float = 0.08
    grad_clip: float = 1.0
    bf16: bool = True
    compile_model: bool = False
    seed: int = 42
    num_workers: int = 2
    eval_every: int = 5
    topk_list: List[int] = field(default_factory=lambda: [1, 5, 10, 20])


@dataclass
class RunConfig:
    name: str = "full_model"
    description: str = "Complete NUR Transformer Encoder-Decoder"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
