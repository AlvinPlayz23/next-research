from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class MoEModelConfig:
    # Model architecture (~4B parameters)
    # Formula: params ≈ 12 * n_layers * d_model^2 (for dense model)
    # With MoE: params ≈ 12 * n_layers * d_model^2 + num_experts * expert_params
    d_model: int = 2048        # Hidden dimension (increased from 384)
    n_heads: int = 32          # Number of attention heads (increased from 8)
    n_layers: int = 32         # Number of transformer layers (increased from 6)
    d_ff: int = 5632           # Feed-forward dimension (increased from 1536)
    batch_size: int = 4        # Reduced batch size for memory (was 24)
    max_steps: int = 1000      # More training steps (was 20)

    # Training parameters
    gradient_accumulation_steps: int = 8  # Increased for effective batch size (was 4)
    muon_lr: float = 0.003                # Lower LR for larger model (was 0.01)

    # Data parameters
    max_seq_len: int = 1024               # Longer sequences (was 512)
    num_documents: int = 5000             # More documents (was 2000)
    max_tokens: int = 2_000_000           # More tokens for training (was 500k)

    # Evaluation
    eval_every: int = 10
    eval_steps: int = 100

    # Regularization
    weight_decay: float = 0.1
    dropout: float = 0.1
    grad_clip: float = 1.0

    # Technical
    use_amp: bool = True
    vocab_size: Optional[int] = None
    log_milestones: Tuple[int, ...] = (2000, 5000, 10000)

    # MoE specific parameters
    num_experts: int = 16                 # More experts for better capacity (was 8)
    expert_top_k: int = 2                 # Keep top-2 routing
    load_balancing_weight: float = 0.01   # Load balancing loss weight

    def __post_init__(self):
        self.d_k = self.d_model // self.n_heads
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
