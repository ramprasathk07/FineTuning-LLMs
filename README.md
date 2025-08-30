# 🚀 Project 1: From Non-Reasoning to Reasoning LLM with SFT + GRPO

This project aims to fine-tune a base **non-reasoning LLM** into a **reasoning-capable LLM** using **Supervised Fine-Tuning (SFT)** followed by **GRPO (Grouped Reinforcement Policy Optimization)**.  

We’ll explore step-by-step how to curate reasoning datasets, train efficiently, and evaluate improvements.

---

## ✅ Task Tracker

### 🔹 Phase 1: Dataset Preparation
- [ ] Collect **non-reasoning dataset** (general instructions / conversations).
- [ ] Curate **reasoning dataset** (math word problems, logic puzzles, step-by-step COT answers).
- [ ] Mix and balance datasets for curriculum learning.
- [ ] Preprocess with tokenizer & length constraints.
- [ ] Create train/val/test splits.

### 🔹 Phase 2: Supervised Fine-Tuning (SFT)
- [ ] Initialize base LLM (Gemma 3-270M or similar).
- [ ] Train on reasoning dataset.
- [ ] Track runs with **Weights & Biases (wandb)**.
- [ ] Evaluate baseline reasoning performance.

### 🔹 Phase 3: GRPO Training
- [ ] Define **reward function** for reasoning depth + correctness.
- [ ] Implement GRPO loop (reward → gradient → update).
- [ ] Add **curriculum rewards** (short → long reasoning).
- [ ] Run training and log metrics.
- [ ] Compare improvements with baseline.

### 🔹 Phase 4: Evaluation
- [ ] Benchmark on **reasoning datasets** (GSM8K, MATH, ARC).
- [ ] Evaluate **COT generation** quality.
- [ ] Visualize performance with graphs.
- [ ] Document insights.

### 🔹 Phase 5: Deployment
- [ ] Package trained model with inference script.
- [ ] Add example notebooks for reasoning queries.
- [ ] Publish results in GitHub + blog.

---

## 📊 Training Dashboard (wandb)

Below is the training loss curve (replace with your own W&B run image):

![W&B Training Graph](assets\AMD_SFT7.png)

---

## 🛠 Tech Stack
- **Model**: Gemma 3-270M / LLaMA / Qwen 2.5 (small-scale first, scale later)
- **Frameworks**: PyTorch, Hugging Face Transformers, TRL (for RLHF/GRPO)
- **Tracking**: Weights & Biases
- **Hardware**: AMD MI300X GPU (massive thanks!)

---

## 🙏 Special Thanks

This project was powered by the **AMD MI300X GPU** 🎉, which I was fortunate enough to win through AMD AI SPRINT: HACKATHON & WORKSHOP SERIES- Bengaluru, INDIA 

The MI300X gave me access to **next-generation compute capabilities** — massive memory bandwidth, optimized parallelism, and cutting-edge AI acceleration cores. Without it, experimenting with **large-scale reasoning models, GRPO fine-tuning, and multi-modal pipelines** would have been nearly impossible on my personal setup.  


Once again, big thanks to **AMD** for making cutting-edge research accessible to independent builders like me 🙌.  

---

## 📌 Notes
- Start small (toy model + toy dataset).  
- Scale gradually to **multi-billion parameter models**.  
- Use **gradient accumulation + mixed precision** for efficiency.  

---
