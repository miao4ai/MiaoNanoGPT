# MiaoNanoGPT — 手撕 Transformer + 多卡并行训练 🚀

> 第二次启程。清空重来，这一次跟着 [Umar Jamil](https://github.com/hkproj) 的教程，把 Transformer 从零敲一遍，再把它跑上多张 GPU。

---

## 🎯 这个仓库要做什么

两件事，一件一件来：

1. **手撕 Transformer** — 严格照着 *Attention Is All You Need* 的原始架构（Encoder–Decoder），一行一行手写，不调 `nn.Transformer`，把论文里的每个公式都跑通。任务选机器翻译（opus_books 数据集）。
2. **多 GPU 并行训练** — 在第 1 步的模型上练习分布式训练：先 `DistributedDataParallel` (DDP)，再往 FSDP / 混合精度 / 梯度累积上扩展。

上一版仓库是照着 nanoGPT 写的 decoder-only GPT，写到一半停了。这次重来，改走 **完整 Encoder–Decoder** 路线，把论文原版结构吃透，再回头看 GPT 就是减法。

---

## 📚 主要参考

| 内容 | 资源 |
|------|------|
| 论文精读 | Umar Jamil — *Attention is all you need (Transformer) — Model explanation (including math)* |
| 手撕代码 | Umar Jamil — *Coding a Transformer from scratch on PyTorch* · [hkproj/pytorch-transformer](https://github.com/hkproj/pytorch-transformer) |
| 分布式训练 | Umar Jamil — *Distributed Training with PyTorch: complete tutorial with cloud infrastructure and code* · [hkproj/pytorch-transformer-distributed](https://github.com/hkproj/pytorch-transformer-distributed) |
| 原始论文 | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) |
| PyTorch 官方 | [DDP Tutorial](https://pytorch.org/tutorials/intermediate/ddp_tutorial.html) |

---

## 🗂 规划的项目结构

```
MiaoNanoGPT/
├── model.py            # 手撕的 Transformer：Embedding / PE / MHA / FFN / LayerNorm / Encoder / Decoder
├── dataset.py          # 双语数据集 + causal mask + padding mask
├── config.py           # 超参数配置
├── train.py            # 单卡训练循环
├── train_ddp.py        # 多卡 DDP 训练
├── translate.py        # 推理：greedy / beam search
├── notebooks/          # 逐层调试、attention 可视化
├── requirements.txt
└── README.md
```

> 文件会随着进度一个个长出来，不提前占坑。

---

## ✅ 进度追踪

### 第一阶段：手撕 Transformer

| 模块 | 说明 | 状态 |
|------|------|:----:|
| InputEmbeddings | token → 向量，乘 `sqrt(d_model)` | ⬜ |
| PositionalEncoding | sin/cos 固定位置编码 | ⬜ |
| LayerNormalization | 手写，不用 `nn.LayerNorm` | ⬜ |
| FeedForwardBlock | Linear → ReLU → Linear | ⬜ |
| MultiHeadAttentionBlock | Q/K/V 投影 + 缩放点积 + 多头拼接 | ⬜ |
| ResidualConnection | 残差 + Norm（Pre-LN / Post-LN 对比） | ⬜ |
| EncoderBlock / Encoder | 自注意力 + FFN × N | ⬜ |
| DecoderBlock / Decoder | 掩码自注意力 + 交叉注意力 + FFN × N | ⬜ |
| ProjectionLayer | 输出映射到词表 | ⬜ |
| build_transformer | 组装完整模型 | ⬜ |
| Tokenizer | HuggingFace `tokenizers`，WordLevel/BPE | ⬜ |
| Dataset & Mask | encoder mask / decoder causal mask | ⬜ |
| 训练循环 | 单卡跑通 + loss 下降 | ⬜ |
| 推理 | greedy decode，能翻出句子 | ⬜ |

### 第二阶段：多 GPU 并行训练

| 主题 | 说明 | 状态 |
|------|------|:----:|
| 分布式原理 | data parallel vs model parallel、all-reduce、ring all-reduce | ⬜ |
| DDP 改造 | `init_process_group` / `DistributedSampler` / 模型包 DDP | ⬜ |
| torchrun 启动 | 单机多卡 → 多机多卡 | ⬜ |
| 断点续训 | rank 0 存 checkpoint，正确恢复 | ⬜ |
| 混合精度 | AMP / bf16，对比吞吐与显存 | ⬜ |
| 梯度累积 | 模拟更大 batch size | ⬜ |
| 性能对比 | 1 卡 vs N 卡，吞吐、显存、收敛曲线 | ⬜ |
| FSDP（进阶） | 参数分片，跑更大的模型 | ⬜ |

---

## 🏃 怎么跑（等代码写好后填坑）

```bash
# 环境
pip install -r requirements.txt

# 单卡训练
python train.py

# 单机多卡（比如 4 张卡）
torchrun --standalone --nproc_per_node=4 train_ddp.py

# 推理
python translate.py "I am not a cat."
```

---

## 📝 学习笔记

写代码过程中的坑、公式推导、维度变换，都记在这里。

- **维度是第一生产力**：每写一层就把 `(batch, seq_len, d_model)` 注释在旁边，形状对了一半 bug 就没了。
- 待续……

---

## 🐾 关于

Miao 的 LLM 学习仓库。慢慢写，写清楚，比写快重要。冲鸭 🥳
