# Migration from DeepSeek to Qwen3-Next

## Overview
This repository has been migrated from DeepSeek V3.2 architecture to Qwen3-Next architecture while preserving all data processing, training utilities, and MoE components.

## Changes Made

### 1. Model Architecture Replacement
- **Removed**: `deepseek_modeling.py` and `configuration_deepseek.py`
- **Added**: `configuration_qwen3_next.py` and `modeling_qwen3_next.py`
- **Architecture**: Qwen3-Next uses hybrid attention (full attention + linear attention with Gated Delta Net)

### 2. Deleted DeepSeek-Specific Components
The following DeepSeek-specific directories were removed as they were experiment-specific:
- `experiments/` - All DeepSeek sparse attention experiments
- `_course/` - DeepSeek-specific course materials
- `interpretability/` - DeepSeek-specific interpretability tools
- `DeepSeek_V3_2.pdf` - DeepSeek documentation

### 3. Preserved Components
All the following were kept unchanged:
- `data/` - Data loading and processing utilities
- `models/` - MoE components (experts, routers, layers)
- `training/` - Training loop and evaluation
- `optimizers/` - Muon optimizer
- `utils/` - Helper functions and profiling tools
- `configs/` - MoE configuration

### 4. Updated Documentation
- `README.md` - Updated to reflect Qwen3-Next architecture
- `RESEARCH_QUESTIONS.md` - Updated with Qwen3-Next specific research questions
- Repository renamed from `deepseek-sparse-attention-research` to `qwen3-next-research`

## Key Differences: DeepSeek vs Qwen3-Next

### DeepSeek V3.2
- Multi-Head Latent Attention (MHLA)
- Lightning Indexer for sparse attention
- Top-K token selection
- Focused on sparse attention mechanisms

### Qwen3-Next
- Hybrid attention architecture (full + linear)
- Gated Delta Net for linear attention
- RoPE embeddings with partial rotary factor
- Mixture of Experts with shared experts
- Layer-wise attention type configuration

## Training
The training script (`train_moe.py`) remains compatible and uses the MoE configuration. The model architecture is now based on the existing MoE implementation in `models/moe_llm.py`.

## Next Steps
1. Run `pip install -r requirements.txt` to install dependencies
2. Execute `python train_moe.py` to train the MoE model
3. Conduct new experiments specific to Qwen3-Next architecture

## Research Opportunities
- Investigate optimal hybrid attention ratios
- Explore Gated Delta Net performance characteristics
- Analyze MoE routing patterns with Qwen3-Next
- Compare training dynamics vs DeepSeek architecture

