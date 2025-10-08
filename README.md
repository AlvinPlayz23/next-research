# Qwen3-Next Research

[![Discord](https://img.shields.io/badge/Discord-Join%20Community-7289DA?style=for-the-badge&logo=discord&logoColor=white)](https://discord.gg/6AbXGpKTwN)

Research implementation of Qwen3-Next model architecture with Mixture of Experts. This repository contains the Qwen3-Next model implementation for training and experimentation.

## 🎯 Overview

This repository implements Qwen3-Next's advanced architecture:

- **Hybrid Attention**: Combination of full attention and linear attention layers
- **Gated Delta Net**: Efficient linear attention mechanism
- **Mixture of Experts (MoE)**: Sparse expert routing with shared experts
- **RoPE Embeddings**: Rotary position embeddings for better positional encoding

## 🚀 Quick Start

```bash
git clone https://github.com/yourusername/qwen3-next-research.git
cd qwen3-next-research
pip install -r requirements.txt

# Train the MoE model (~4B parameters)
python train_moe.py
```

**📖 Documentation:**
- **[QUICK_START.md](QUICK_START.md)** - Get started in 3 commands ⚡
- **[HOW_TO_RUN.md](HOW_TO_RUN.md)** - Comprehensive training guide 📚
- **[MODEL_CONFIGS.md](MODEL_CONFIGS.md)** - Pre-configured model sizes 🎛️
- **[MIGRATION_NOTES.md](MIGRATION_NOTES.md)** - Architecture details 🏗️

**🧮 Tools:**
- **`python calculate_params.py`** - Estimate model size and memory requirements

## 📊 Model Specifications

**Current Configuration (~4B Parameters):**
- Hidden Dimension: 2048
- Layers: 32
- Attention Heads: 32
- MoE Experts: 16 (top-2 routing)
- Sequence Length: 1024 tokens
- Estimated VRAM: 16-20GB

**Easily adjustable** - See `configs/moe_config.py` to scale up or down

## 🏗️ Repository Structure

```
├── models/                    # Core implementations
│   ├── components.py         # MoE components (experts, routers)
│   ├── layers.py            # Transformer layers with MoE
│   └── moe_llm.py          # Complete MoE LLM model
├── training/                 # Training utilities
│   ├── trainer.py           # Training loop
│   └── evaluation.py        # Evaluation metrics
├── data/                     # Data processing
│   ├── dataset.py           # Dataset classes
│   └── loader.py            # Data loading utilities
├── configs/                  # Configuration files
│   └── moe_config.py        # MoE model configuration
├── optimizers/               # Custom optimizers
├── utils/                    # Utility functions
├── configuration_qwen3_next.py  # Qwen3-Next configuration
└── modeling_qwen3_next.py       # Qwen3-Next model implementation
```

## 🔑 Key Features

1. **Hybrid Attention Architecture** - Combines full attention and linear attention for efficiency
2. **Gated Delta Net** - Advanced linear attention mechanism with gating
3. **Sparse MoE** - Mixture of Experts with top-k routing and shared experts
4. **Flexible Configuration** - Easy to customize model architecture and training parameters

## 🤝 Contributing

We welcome contributions in:
- Model architecture improvements
- Training optimizations
- New experiments and benchmarks
- Documentation improvements

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

- **Qwen Team** for the Qwen3-Next architecture
- **Alibaba Group** for open-sourcing the model

---

**Ready to train Qwen3-Next?** Start with `python train_moe.py`

**Happy Researching! 🚀🧠**