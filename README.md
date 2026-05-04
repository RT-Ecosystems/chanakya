# 🏛️ Chanakya — Indian AI Training Library

**Creator: A.S. Rajput (GyanAISystems)** 🇮🇳

> *"जैसे चाणक्य ने कम resources से बड़ा साम्राज्य बनाया,*
> *वैसे यह library कम VRAM से बड़े models train करती है।"*

---

## 🚀 Features

| Feature | Description | Benefit |
|---------|-------------|---------|
| **MoE** | Mixture of Experts | RAM ÷4 |
| **MLA** | Multi-head Latent Attention | Speed ×2 |
| **HSAT** | Hierarchical Supervisor-Assisted Training | Quality +20% |
| **CPU Offload** | Active layer only on GPU | VRAM ÷3 |
| **Layer-wise** | Train layer by layer | Stability +++ |
| **4-bit Quant** | Quantized training | VRAM ÷4 |

---

## 📦 Installation

```bash
pip install -e .
```

## 🔥 Quick Start

```python
from chanakya.core.moe import MoELayer
from chanakya.core.mla import MLAttention
from chanakya.core.hsat import HSATSupervisor
from chanakya.trainer.pretrain import ChanakyaTrainer

# Model बनाओ
model = ChanakyaTrainer(
    vocab_size=32000,
    hidden_size=4096,    # 11B के लिए
    num_layers=32,
    use_moe=True,
    use_hsat=True,
    cpu_offload=True,
)

# Train करो
model.train(dataset="your_data")
```

---

## 📁 Structure

```
chanakya/
├── core/
│   ├── moe.py       # Mixture of Experts
│   ├── mla.py       # Multi-head Latent Attention
│   ├── hsat.py      # Supervisor Assistant Training
│   ├── rope.py      # Rotary Position Embedding
│   └── norm.py      # RMSNorm
├── memory/
│   ├── offload.py   # CPU Offloading
│   ├── quantize.py  # 4-bit/8-bit Quantization
│   └── checkpoint.py # Gradient Checkpointing
├── trainer/
│   ├── layerwise.py # Layer-wise Training
│   ├── pretrain.py  # Pre-training
│   └── sft.py       # Supervised Fine-Tuning
└── utils/
    ├── monitor.py   # Training Monitor
    └── save.py      # Save & Upload
```

---

## 🇮🇳 Made in India | GyanAISystems
