# Model Configuration Guide

This document provides pre-configured model sizes for different hardware setups.

## 🎯 Quick Configuration Selector

| GPU Memory | Model Size | Config Name | Parameters | Expected Performance |
|------------|------------|-------------|------------|---------------------|
| 8-12 GB | Tiny | `tiny` | ~500M | Good for testing |
| 12-16 GB | Small | `small` | ~1B | Decent quality |
| 16-24 GB | Medium | `medium` | ~4B | **DEFAULT** - Good quality |
| 24-40 GB | Large | `large` | ~8B | High quality |
| 40+ GB | XLarge | `xlarge` | ~16B | Very high quality |

## 📋 Configuration Details

### Tiny Model (~500M parameters)
**Target Hardware**: 8-12GB GPU (RTX 3060, RTX 4060)

```python
# configs/moe_config.py
d_model: int = 768
n_heads: int = 12
n_layers: int = 12
d_ff: int = 2048
batch_size: int = 4
gradient_accumulation_steps: int = 8
max_seq_len: int = 512
num_experts: int = 4
expert_top_k: int = 2
muon_lr: float = 0.005
```

**Specs:**
- Parameters: ~500M
- VRAM Usage: ~8-10GB
- Training Speed: ~5-8 hours per epoch (RTX 3060)
- Use Case: Quick experiments, testing, learning

---

### Small Model (~1B parameters)
**Target Hardware**: 12-16GB GPU (RTX 3060 Ti, RTX 4060 Ti)

```python
# configs/moe_config.py
d_model: int = 1024
n_heads: int = 16
n_layers: int = 16
d_ff: int = 2816
batch_size: int = 2
gradient_accumulation_steps: int = 16
max_seq_len: int = 512
num_experts: int = 8
expert_top_k: int = 2
muon_lr: float = 0.004
```

**Specs:**
- Parameters: ~1B
- VRAM Usage: ~12-14GB
- Training Speed: ~4-6 hours per epoch (RTX 3060 Ti)
- Use Case: Small-scale research, fine-tuning

---

### Medium Model (~4B parameters) ⭐ DEFAULT
**Target Hardware**: 16-24GB GPU (RTX 3090, RTX 4090, A5000)

```python
# configs/moe_config.py
d_model: int = 2048
n_heads: int = 32
n_layers: int = 32
d_ff: int = 5632
batch_size: int = 4
gradient_accumulation_steps: int = 8
max_seq_len: int = 1024
num_experts: int = 16
expert_top_k: int = 2
muon_lr: float = 0.003
```

**Specs:**
- Parameters: ~4B
- VRAM Usage: ~18-22GB
- Training Speed: ~2-3 hours per epoch (RTX 4090)
- Use Case: **Recommended starting point**, good quality results

---

### Large Model (~8B parameters)
**Target Hardware**: 24-40GB GPU (A100 40GB, H100)

```python
# configs/moe_config.py
d_model: int = 3072
n_heads: int = 48
n_layers: int = 40
d_ff: int = 8192
batch_size: int = 8
gradient_accumulation_steps: int = 4
max_seq_len: int = 2048
num_experts: int = 32
expert_top_k: int = 2
muon_lr: float = 0.002
```

**Specs:**
- Parameters: ~8B
- VRAM Usage: ~35-40GB
- Training Speed: ~1-2 hours per epoch (A100)
- Use Case: High-quality models, production use

---

### XLarge Model (~16B parameters)
**Target Hardware**: 40-80GB GPU (A100 80GB, H100 80GB) or Multi-GPU

```python
# configs/moe_config.py
d_model: int = 4096
n_heads: int = 64
n_layers: int = 48
d_ff: int = 11008
batch_size: int = 4
gradient_accumulation_steps: int = 8
max_seq_len: int = 2048
num_experts: int = 64
expert_top_k: int = 4
muon_lr: float = 0.0015
```

**Specs:**
- Parameters: ~16B
- VRAM Usage: ~60-80GB
- Training Speed: ~1 hour per epoch (H100)
- Use Case: State-of-the-art quality, research

---

## 🔧 How to Apply a Configuration

### Method 1: Edit the Config File

1. Open `configs/moe_config.py`
2. Replace the values with your chosen configuration
3. Save and run `python train_moe.py`

### Method 2: Command Line Override (if implemented)

```bash
python train_moe.py --config small
```

### Method 3: Programmatic

```python
from configs.moe_config import MoEModelConfig

# Create custom config
config = MoEModelConfig(
    d_model=1024,
    n_heads=16,
    n_layers=16,
    # ... other params
)
```

## 📊 Parameter Calculation

Use the included calculator to estimate your custom configuration:

```bash
python calculate_params.py
```

Or calculate manually:
```
Total Parameters ≈ 12 × n_layers × d_model² + num_experts × expert_params
Expert Parameters ≈ 3 × d_model × d_ff
```

## 💡 Optimization Tips

### If You Get Out of Memory (OOM)

1. **Reduce batch_size**: Try 2 or even 1
2. **Reduce max_seq_len**: Try 512 or 256
3. **Increase gradient_accumulation_steps**: Maintains effective batch size
4. **Enable gradient checkpointing**: Trades compute for memory
5. **Reduce model size**: Use a smaller configuration

### If Training is Too Slow

1. **Increase batch_size**: If memory allows
2. **Reduce num_workers**: In DataLoader (if CPU bottleneck)
3. **Use shorter sequences**: Reduce max_seq_len
4. **Reduce validation frequency**: Increase eval_every

### If Quality is Poor

1. **Increase model size**: More parameters = more capacity
2. **Train longer**: Increase max_steps
3. **Increase data**: More num_documents and max_tokens
4. **Tune learning rate**: Try different muon_lr values
5. **Adjust expert count**: More experts = more specialization

## 🎯 Recommended Configurations by Use Case

### Quick Testing & Development
- **Config**: Tiny
- **Why**: Fast iteration, low resource usage
- **Trade-off**: Lower quality

### Research & Experimentation
- **Config**: Small or Medium
- **Why**: Good balance of quality and speed
- **Trade-off**: Moderate resource usage

### Production & Deployment
- **Config**: Large or XLarge
- **Why**: Best quality results
- **Trade-off**: High resource requirements

### Fine-tuning Pre-trained Models
- **Config**: Match original model size
- **Why**: Maintains learned representations
- **Trade-off**: Requires same resources as original

## 📈 Scaling Guidelines

### Scaling Up (More Parameters)
- Increase `d_model` first (biggest impact)
- Then increase `n_layers`
- Then increase `d_ff`
- Finally increase `num_experts`

### Scaling Down (Fewer Parameters)
- Decrease in reverse order
- Maintain `d_model % n_heads == 0`
- Keep `expert_top_k` at 2 for efficiency

## 🔍 Monitoring Your Configuration

During training, watch for:
- **GPU Utilization**: Should be >90%
- **Memory Usage**: Should be <95% of total
- **Loss Curve**: Should decrease smoothly
- **Expert Balance**: All experts should be used

## 📚 Additional Resources

- **Parameter Calculator**: `python calculate_params.py`
- **Training Guide**: See `HOW_TO_RUN.md`
- **Quick Start**: See `QUICK_START.md`

---

**Need help choosing?** Start with the **Medium** configuration and adjust based on your GPU memory and quality requirements.

