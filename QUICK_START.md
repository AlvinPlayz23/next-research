# Quick Start Guide - Qwen3-Next Training

## ⚡ TL;DR - Run in 3 Commands

```bash
cd qwen3-next-research
pip install -r requirements.txt
python train_moe.py
```

## 📊 Current Model Configuration (~4B Parameters)

| Parameter | Value | Description |
|-----------|-------|-------------|
| `d_model` | 2048 | Hidden dimension |
| `n_heads` | 32 | Attention heads |
| `n_layers` | 32 | Transformer layers |
| `d_ff` | 5632 | Feed-forward dim |
| `num_experts` | 16 | MoE experts |
| `batch_size` | 4 | Batch size |
| `max_seq_len` | 1024 | Sequence length |
| `max_steps` | 1000 | Training steps |

**Estimated Parameters**: ~4 billion
**Estimated VRAM**: 16-20GB
**Estimated Training Time**: 2-3 hours (RTX 3090)

## 🎛️ Quick Configuration Changes

### Make Model Smaller (for 8-12GB GPU)

Edit `configs/moe_config.py`:

```python
d_model: int = 1024        # Was 2048
n_heads: int = 16          # Was 32
n_layers: int = 16         # Was 32
d_ff: int = 2816           # Was 5632
batch_size: int = 2        # Was 4
max_seq_len: int = 512     # Was 1024
num_experts: int = 8       # Was 16
```

**Result**: ~1B parameters, ~8GB VRAM

### Make Model Larger (for 40GB+ GPU)

```python
d_model: int = 3072        # Was 2048
n_heads: int = 48          # Was 32
n_layers: int = 40         # Was 32
d_ff: int = 8192           # Was 5632
batch_size: int = 8        # Was 4
max_seq_len: int = 2048    # Was 1024
num_experts: int = 32      # Was 16
```

**Result**: ~8B parameters, ~40GB VRAM

## 🔍 What Happens When You Run

1. **System Check**: Detects GPU and memory
2. **Data Loading**: Downloads and caches HuggingFace dataset
3. **Tokenization**: Tokenizes text (cached after first run)
4. **Model Init**: Creates ~4B parameter MoE model
5. **Training**: Trains for 1000 steps with validation
6. **Results**: Prints final metrics and saves plots

## 📁 Files Created During Training

```
qwen3-next-research/
├── data_cache/                          # Cached tokenized data
│   └── tokenized_data_5000_2000000.pkl
├── training_loss.png                    # Loss curve plot
└── [checkpoints if enabled]             # Model checkpoints
```

## 🚨 Common Issues & Quick Fixes

| Issue | Quick Fix |
|-------|-----------|
| Out of Memory | Reduce `batch_size` to 2 or 1 |
| Too Slow | Reduce `max_seq_len` to 512 |
| CUDA Error | Update PyTorch: `pip install --upgrade torch` |
| Import Error | Install missing package: `pip install [package]` |

## 📈 Understanding Output

```
Step 100/1000 | Loss: 3.45 | Acc: 0.32 | PPL: 31.5
```

- **Loss**: Lower is better (good: <2.0, excellent: <1.5)
- **Acc**: Token accuracy (good: >0.4, excellent: >0.6)
- **PPL**: Perplexity (good: <10, excellent: <5)

## 🎯 After Training

Your trained model will be in memory. To save it:

```python
# Add to train_moe.py after training
torch.save({
    'model_state_dict': model.state_dict(),
    'config': config,
}, 'qwen3_moe_model.pt')
```

To load and use:

```python
checkpoint = torch.load('qwen3_moe_model.pt')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
```

## 💡 Pro Tips

1. **First run takes longer** - data is being downloaded and cached
2. **Subsequent runs are faster** - data is loaded from cache
3. **Monitor GPU usage** - Run `nvidia-smi` in another terminal
4. **Start small** - Test with smaller config first, then scale up
5. **Save checkpoints** - Add checkpoint saving to avoid losing progress

## 🔗 More Information

- **Detailed Guide**: See `HOW_TO_RUN.md`
- **Architecture Info**: See `MIGRATION_NOTES.md`
- **Research Ideas**: See `RESEARCH_QUESTIONS.md`

---

**Questions?** Check `HOW_TO_RUN.md` for detailed troubleshooting and configuration options.

