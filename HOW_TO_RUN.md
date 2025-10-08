# How to Run Qwen3-Next Research Training

## 📋 Prerequisites

### System Requirements
- **GPU**: NVIDIA GPU with at least 16GB VRAM (24GB+ recommended for 4B model)
- **RAM**: 32GB+ system RAM recommended
- **Storage**: ~10GB free space for data caching
- **OS**: Windows, Linux, or macOS with CUDA support

### Software Requirements
- Python 3.8 or higher
- CUDA 11.8+ (for GPU training)
- pip package manager

## 🚀 Quick Start

### Step 1: Install Dependencies

```bash
# Navigate to the research directory
cd qwen3-next-research

# Install required packages
pip install -r requirements.txt
```

**Key Dependencies:**
- `torch` - PyTorch deep learning framework
- `transformers` - Hugging Face transformers library
- `datasets` - Hugging Face datasets library
- `torchtune` - For RoPE embeddings
- `tqdm` - Progress bars
- `matplotlib` - For plotting training curves

### Step 2: Verify Installation

```bash
# Check if PyTorch can detect your GPU
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
```

Expected output:
```
CUDA available: True
GPU: NVIDIA GeForce RTX 3090 (or your GPU name)
```

### Step 3: Run Training

```bash
# Start training the MoE model
python train_moe.py
```

## 📊 Model Configuration

The model is configured in `configs/moe_config.py` with ~4B parameters:

### Architecture Details
```python
d_model: 2048        # Hidden dimension
n_heads: 32          # Number of attention heads  
n_layers: 32         # Number of transformer layers
d_ff: 5632           # Feed-forward dimension
num_experts: 16      # Number of MoE experts
expert_top_k: 2      # Top-K expert routing
```

### Parameter Count Estimation
- **Base Transformer**: ~12 × n_layers × d_model² ≈ 3.2B parameters
- **MoE Experts**: num_experts × expert_params ≈ 0.8B parameters
- **Total**: ~4B parameters

### Training Configuration
```python
batch_size: 4                      # Batch size per GPU
gradient_accumulation_steps: 8     # Effective batch size = 32
max_steps: 1000                    # Training steps
muon_lr: 0.003                     # Learning rate
max_seq_len: 1024                  # Sequence length
```

## 🎛️ Adjusting Model Size

### For Smaller GPUs (8-12GB VRAM)

Edit `configs/moe_config.py`:

```python
# Smaller model (~1B parameters)
d_model: 1024
n_heads: 16
n_layers: 16
d_ff: 2816
batch_size: 2
gradient_accumulation_steps: 16
max_seq_len: 512
num_experts: 8
```

### For Larger GPUs (40GB+ VRAM)

```python
# Larger model (~8B parameters)
d_model: 3072
n_heads: 48
n_layers: 40
d_ff: 8192
batch_size: 8
gradient_accumulation_steps: 4
max_seq_len: 2048
num_experts: 32
```

## 📁 Data Configuration

### Default Dataset
- **Source**: HuggingFace `smollm-corpus` (cosmopedia-v2)
- **Documents**: 5,000 documents
- **Tokens**: 2,000,000 tokens
- **Caching**: Data is cached in `data_cache/` after first load

### Using Custom Data

Modify `data/loader.py` to load your own dataset:

```python
# Example: Load from local text files
def load_custom_data(config):
    texts = []
    for file in glob.glob("your_data/*.txt"):
        with open(file, 'r') as f:
            texts.append(f.read())
    # ... tokenize and return
```

## 🔧 Training Options

### Monitor Training Progress

The training script outputs:
- Loss curves (saved as PNG)
- Validation metrics every N steps
- GPU memory usage
- Training speed (tokens/sec)

### Checkpointing

Models are automatically saved during training. To resume:

```python
# In train_moe.py, add checkpoint loading
checkpoint = torch.load('checkpoint.pt')
model.load_state_dict(checkpoint['model_state_dict'])
```

### Mixed Precision Training

Enabled by default with `use_amp: True` in config. Disable if you encounter issues:

```python
use_amp: False  # In moe_config.py
```

## 📈 Expected Training Time

On a single RTX 3090 (24GB):
- **1000 steps**: ~2-3 hours
- **Full epoch**: ~8-12 hours (depends on data size)

On a single RTX 4090 (24GB):
- **1000 steps**: ~1.5-2 hours
- **Full epoch**: ~5-8 hours

## 🐛 Troubleshooting

### Out of Memory (OOM) Errors

1. **Reduce batch size**:
   ```python
   batch_size: 2  # or even 1
   ```

2. **Reduce sequence length**:
   ```python
   max_seq_len: 512  # or 256
   ```

3. **Enable gradient checkpointing** (add to model):
   ```python
   model.gradient_checkpointing_enable()
   ```

4. **Reduce model size**:
   ```python
   d_model: 1024
   n_layers: 16
   ```

### Slow Training

1. **Increase batch size** (if memory allows)
2. **Reduce `num_workers`** in DataLoader if CPU is bottleneck
3. **Use faster data loading** (pre-tokenize and cache)

### CUDA Errors

1. **Update PyTorch**:
   ```bash
   pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

2. **Check CUDA compatibility**:
   ```bash
   nvidia-smi  # Check CUDA version
   ```

## 📊 Monitoring Training

### View Training Logs

Training outputs are printed to console:
```
🔍 Device: CUDA
GPU: NVIDIA GeForce RTX 3090
Memory: 24.0 GB

📊 Dataset: 9000 train, 1000 val samples

🧪 TRAINING: Mixture of Experts Model
============================================================
📋 MoE Model Configuration:
   Architecture: 2048d, 32L, 32H, 5632ff
   MoE: 16 experts, top-2 routing
   Training: 1000 steps, batch size 4
   Data: 2,000,000 tokens, seq_len 1024
```

### Training Metrics

- **Loss**: Cross-entropy loss (lower is better)
- **Accuracy**: Token prediction accuracy
- **Perplexity**: exp(loss) - measures model uncertainty
- **Load Balance Loss**: MoE expert utilization

## 🎯 Next Steps After Training

1. **Evaluate the model** on test data
2. **Export for inference** (convert to HuggingFace format)
3. **Fine-tune** on specific tasks
4. **Experiment** with different architectures
5. **Analyze** expert routing patterns

## 📚 Additional Resources

- **Qwen3-Next Paper**: [Link to paper if available]
- **MoE Training Guide**: See `MIGRATION_NOTES.md`
- **Research Questions**: See `RESEARCH_QUESTIONS.md`

## 💡 Tips for Better Results

1. **Warmup learning rate** for first 10% of training
2. **Use cosine decay** for learning rate schedule
3. **Monitor expert utilization** to ensure balanced routing
4. **Validate frequently** to catch overfitting early
5. **Save checkpoints** regularly

## 🤝 Getting Help

If you encounter issues:
1. Check the troubleshooting section above
2. Review error messages carefully
3. Verify GPU memory usage with `nvidia-smi`
4. Check that all dependencies are installed correctly

---

**Ready to train?** Run `python train_moe.py` and watch your model learn! 🚀

