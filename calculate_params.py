#!/usr/bin/env python3
"""
Parameter Calculator for Qwen3-Next MoE Model

This script helps you estimate the number of parameters and memory requirements
for different model configurations before training.

Usage:
    python calculate_params.py
    
Or import and use:
    from calculate_params import estimate_model_size
    params, memory = estimate_model_size(d_model=2048, n_layers=32, ...)
"""

def estimate_model_size(
    d_model: int = 2048,
    n_heads: int = 32,
    n_layers: int = 32,
    d_ff: int = 5632,
    num_experts: int = 16,
    expert_top_k: int = 2,
    vocab_size: int = 50000,
    max_seq_len: int = 1024,
    batch_size: int = 4,
):
    """
    Estimate model parameters and memory requirements.
    
    Args:
        d_model: Hidden dimension
        n_heads: Number of attention heads
        n_layers: Number of transformer layers
        d_ff: Feed-forward dimension
        num_experts: Number of MoE experts
        expert_top_k: Number of experts activated per token
        vocab_size: Vocabulary size
        max_seq_len: Maximum sequence length
        batch_size: Batch size for training
        
    Returns:
        dict: Contains parameter counts and memory estimates
    """
    
    # Embedding parameters
    embedding_params = vocab_size * d_model
    
    # Per-layer parameters
    # Attention: Q, K, V projections + output projection
    attention_params = 4 * (d_model * d_model)
    
    # Layer norms (2 per layer)
    norm_params = 2 * d_model
    
    # MoE parameters per layer
    # Router
    router_params = d_model * num_experts
    
    # Each expert: gate_proj + up_proj + down_proj
    expert_params = (d_model * d_ff) + (d_model * d_ff) + (d_ff * d_model)
    total_expert_params = num_experts * expert_params
    
    # Total per layer
    params_per_layer = attention_params + norm_params + router_params + total_expert_params
    
    # Total model parameters
    total_params = embedding_params + (n_layers * params_per_layer) + d_model  # final norm
    
    # Memory estimates (in GB)
    # Model weights (FP32)
    model_memory_fp32 = (total_params * 4) / (1024**3)
    
    # Model weights (FP16/BF16)
    model_memory_fp16 = (total_params * 2) / (1024**3)
    
    # Activations (rough estimate)
    # batch_size * seq_len * d_model * n_layers * 4 (for intermediate activations)
    activation_memory = (batch_size * max_seq_len * d_model * n_layers * 4 * 4) / (1024**3)
    
    # Optimizer states (Adam: 2x model params for momentum and variance)
    optimizer_memory = model_memory_fp32 * 2
    
    # Total training memory (FP16 mixed precision)
    total_training_memory = model_memory_fp16 + activation_memory + optimizer_memory
    
    # Active parameters per forward pass (only top-k experts are used)
    active_expert_params = expert_top_k * expert_params
    active_params_per_layer = attention_params + norm_params + router_params + active_expert_params
    active_total_params = embedding_params + (n_layers * active_params_per_layer) + d_model
    
    return {
        'total_params': total_params,
        'total_params_billions': total_params / 1e9,
        'active_params': active_total_params,
        'active_params_billions': active_total_params / 1e9,
        'embedding_params': embedding_params,
        'params_per_layer': params_per_layer,
        'expert_params': expert_params,
        'model_memory_fp32_gb': model_memory_fp32,
        'model_memory_fp16_gb': model_memory_fp16,
        'activation_memory_gb': activation_memory,
        'optimizer_memory_gb': optimizer_memory,
        'total_training_memory_gb': total_training_memory,
    }


def print_model_stats(config_name: str, **kwargs):
    """Print formatted model statistics."""
    stats = estimate_model_size(**kwargs)
    
    print(f"\n{'='*70}")
    print(f"  {config_name}")
    print(f"{'='*70}")
    print(f"\n📊 Model Configuration:")
    print(f"   Hidden Dim (d_model):     {kwargs.get('d_model', 2048):,}")
    print(f"   Layers (n_layers):        {kwargs.get('n_layers', 32):,}")
    print(f"   Attention Heads:          {kwargs.get('n_heads', 32):,}")
    print(f"   Feed-Forward Dim:         {kwargs.get('d_ff', 5632):,}")
    print(f"   MoE Experts:              {kwargs.get('num_experts', 16):,}")
    print(f"   Top-K Routing:            {kwargs.get('expert_top_k', 2):,}")
    print(f"   Vocabulary Size:          {kwargs.get('vocab_size', 50000):,}")
    print(f"   Max Sequence Length:      {kwargs.get('max_seq_len', 1024):,}")
    print(f"   Batch Size:               {kwargs.get('batch_size', 4):,}")
    
    print(f"\n🔢 Parameter Counts:")
    print(f"   Total Parameters:         {stats['total_params']:,} ({stats['total_params_billions']:.2f}B)")
    print(f"   Active Parameters:        {stats['active_params']:,} ({stats['active_params_billions']:.2f}B)")
    print(f"   Embedding Parameters:     {stats['embedding_params']:,}")
    print(f"   Parameters per Layer:     {stats['params_per_layer']:,}")
    print(f"   Parameters per Expert:    {stats['expert_params']:,}")
    
    print(f"\n💾 Memory Requirements:")
    print(f"   Model (FP32):             {stats['model_memory_fp32_gb']:.2f} GB")
    print(f"   Model (FP16):             {stats['model_memory_fp16_gb']:.2f} GB")
    print(f"   Activations:              {stats['activation_memory_gb']:.2f} GB")
    print(f"   Optimizer States:         {stats['optimizer_memory_gb']:.2f} GB")
    print(f"   Total Training (FP16):    {stats['total_training_memory_gb']:.2f} GB")
    
    print(f"\n💡 Recommendations:")
    if stats['total_training_memory_gb'] < 12:
        print(f"   ✅ Should fit on most modern GPUs (12GB+)")
    elif stats['total_training_memory_gb'] < 24:
        print(f"   ⚠️  Requires high-end GPU (RTX 3090/4090, 24GB)")
    elif stats['total_training_memory_gb'] < 40:
        print(f"   ⚠️  Requires professional GPU (A100 40GB)")
    else:
        print(f"   ❌ Requires multiple GPUs or A100 80GB")
    
    print(f"{'='*70}\n")


def main():
    """Run parameter calculations for common configurations."""
    
    print("\n🧮 Qwen3-Next MoE Parameter Calculator")
    print("=" * 70)
    
    # Small model (~1B parameters)
    print_model_stats(
        "Small Model (~1B Parameters) - For 8-12GB GPUs",
        d_model=1024,
        n_heads=16,
        n_layers=16,
        d_ff=2816,
        num_experts=8,
        expert_top_k=2,
        vocab_size=50000,
        max_seq_len=512,
        batch_size=2,
    )
    
    # Medium model (~4B parameters) - DEFAULT
    print_model_stats(
        "Medium Model (~4B Parameters) - For 16-24GB GPUs [DEFAULT]",
        d_model=2048,
        n_heads=32,
        n_layers=32,
        d_ff=5632,
        num_experts=16,
        expert_top_k=2,
        vocab_size=50000,
        max_seq_len=1024,
        batch_size=4,
    )
    
    # Large model (~8B parameters)
    print_model_stats(
        "Large Model (~8B Parameters) - For 40GB+ GPUs",
        d_model=3072,
        n_heads=48,
        n_layers=40,
        d_ff=8192,
        num_experts=32,
        expert_top_k=2,
        vocab_size=50000,
        max_seq_len=2048,
        batch_size=8,
    )
    
    print("\n💡 Tips:")
    print("   - Reduce batch_size if you get OOM errors")
    print("   - Reduce max_seq_len to save memory")
    print("   - Use gradient_accumulation_steps to increase effective batch size")
    print("   - FP16 mixed precision is enabled by default (saves ~50% memory)")
    print("\n📝 To use a configuration, edit configs/moe_config.py with the values above.\n")


if __name__ == "__main__":
    main()

