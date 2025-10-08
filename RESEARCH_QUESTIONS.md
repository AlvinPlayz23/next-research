# Qwen3-Next Research Questions

## Core Architecture
1. **How does the hybrid attention (full + linear) affect training dynamics?**
2. **What is the optimal ratio of full attention to linear attention layers?**
3. **How does Gated Delta Net compare to standard attention mechanisms?**

## Mixture of Experts
4. **What is the optimal number of experts for different model sizes?**
5. **How does expert routing affect model performance and training stability?**
6. **What is the impact of shared experts vs. routed experts?**

## Training Optimization
7. **How does the Muon optimizer perform compared to AdamW for this architecture?**
8. **What are the optimal learning rates for different components?**
9. **How does gradient accumulation affect MoE training?**