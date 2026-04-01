# Transformer 多头自注意力机制笔记

> 学习日期：2026-03-18
> 用途：面试复习 / 深度学习基础

---

## 一、注意力机制的核心思想

**一句话概括**：注意力机制让模型知道"重点关注哪里"。

```
输入序列: "我 爱 北京 天安门"
              ↓
注意力机制: "爱" 这个词，应该更多关注 "我" 和 "北京"
            而不是平均关注所有词
```

---

## 二、自注意力机制（Self-Attention）

### 2.1 三个核心向量

对于输入序列中的每个词，生成三个向量：

| 向量 | 符号 | 含义 |
|------|------|------|
| Query | Q | "我在找什么"（查询向量） |
| Key | K | "我是什么"（键向量，用于被匹配） |
| Value | V | "我的内容是什么"（值向量，实际信息） |

```
输入 X (词嵌入)
    ↓ 线性变换
Q = X @ W_Q    ← "我想找什么"
K = X @ W_K    ← "我是什么特征"
V = X @ W_V    ← "我的实际内容"
```

### 2.2 注意力计算公式

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V
$$

### 2.3 计算步骤详解

```
输入: X = [x₁, x₂, x₃, ..., xₙ]  (n 个词，每个词 d_model 维)

Step 1: 线性变换得到 Q, K, V
┌─────────────────────────────────────────────────────────────────┐
│  Q = X @ W_Q    shape: (n, d_k)                                │
│  K = X @ W_K    shape: (n, d_k)                                │
│  V = X @ W_V    shape: (n, d_v)                                │
└─────────────────────────────────────────────────────────────────┘

Step 2: 计算注意力分数（Q 和 K 的点积）
┌─────────────────────────────────────────────────────────────────┐
│  scores = Q @ K^T    shape: (n, n)                             │
│                                                                 │
│  含义：scores[i][j] = 第 i 个词对第 j 个词的关注程度           │
└─────────────────────────────────────────────────────────────────┘

Step 3: 缩放（防止梯度消失）
┌─────────────────────────────────────────────────────────────────┐
│  scores = scores / sqrt(d_k)                                   │
│                                                                 │
│  原因：点积结果可能很大，softmax 后梯度会很小                  │
└─────────────────────────────────────────────────────────────────┘

Step 4: Softmax 归一化（得到注意力权重）
┌─────────────────────────────────────────────────────────────────┐
│  attention_weights = softmax(scores, dim=-1)    shape: (n, n)  │
│                                                                 │
│  每行和为 1，表示一个词对其他所有词的关注分布                  │
└─────────────────────────────────────────────────────────────────┘

Step 5: 加权求和（得到输出）
┌─────────────────────────────────────────────────────────────────┐
│  output = attention_weights @ V    shape: (n, d_v)             │
│                                                                 │
│  每个词的输出 = 所 有词的 Value 的加权和                       │
└─────────────────────────────────────────────────────────────────┘
```

### 2.4 直观例子

```
输入: "我 爱 北京"

计算 "爱" 对其他词的注意力：

┌─────────────────────────────────────────────────────────────────┐
│  Q_爱 @ K_我^T = 0.8    → 高分，"爱"和"我"相关                │
│  Q_爱 @ K_北京^T = 0.6  → 中等分                               │
│  Q_爱 @ K_爱^T = 0.5    → 自身                                │
└─────────────────────────────────────────────────────────────────┘
                          ↓ Softmax
┌─────────────────────────────────────────────────────────────────┐
│  attention_weights = [0.45, 0.35, 0.20]                        │
│                      (对"我")  (对"北京") (对自己)             │
└─────────────────────────────────────────────────────────────────┘
                          ↓ 加权求和
┌─────────────────────────────────────────────────────────────────┐
│  output_爱 = 0.45 * V_我 + 0.35 * V_北京 + 0.20 * V_爱        │
└─────────────────────────────────────────────────────────────────┘
```

---

## 三、多头注意力机制（Multi-Head Attention）

### 3.1 为什么需要多头？

```
单头注意力的问题：
- 只能学习一种"关注模式"
- 无法同时捕获多种语义关系

例子：
- "我 爱 北京 天安门"
- "爱"可能关注"我"（主谓关系）
- "爱"也可能关注"北京"（动宾关系）
- 单头只能学一种
```

### 3.2 多头的思想

```
┌─────────────────────────────────────────────────────────────────┐
│  多头 = 多组独立的 Q, K, V                                      │
│                                                                 │
│  每个头学习不同的"关注模式"：                                  │
│  - Head 1: 语法关系（主谓宾）                                   │
│  - Head 2: 指代关系（它指谁）                                   │
│  - Head 3: 语义相似性                                          │
│  - ...                                                          │
└─────────────────────────────────────────────────────────────────┘
```

### 3.3 计算公式

$$
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, ..., \text{head}_h) W^O
$$

$$
\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)
$$

### 3.4 计算步骤

```
输入: X, shape: (batch, seq_len, d_model)
参数: h 个头，每个头维度 d_k = d_model / h

Step 1: 为每个头生成 Q, K, V
┌─────────────────────────────────────────────────────────────────┐
│  for i in range(h):                                            │
│      Q_i = X @ W_Q_i    shape: (batch, seq_len, d_k)           │
│      K_i = X @ W_K_i    shape: (batch, seq_len, d_k)           │
│      V_i = X @ W_V_i    shape: (batch, seq_len, d_k)           │
└─────────────────────────────────────────────────────────────────┘

Step 2: 每个头独立计算注意力
┌─────────────────────────────────────────────────────────────────┐
│  for i in range(h):                                            │
│      head_i = Attention(Q_i, K_i, V_i)  shape: (batch, seq_len, d_k)│
└─────────────────────────────────────────────────────────────────┘

Step 3: 拼接所有头的输出
┌─────────────────────────────────────────────────────────────────┐
│  concat = Concat(head_1, ..., head_h)  shape: (batch, seq_len, d_model)│
└─────────────────────────────────────────────────────────────────┘

Step 4: 最终线性变换
┌─────────────────────────────────────────────────────────────────┐
│  output = concat @ W_O    shape: (batch, seq_len, d_model)     │
└─────────────────────────────────────────────────────────────────┘
```

### 3.5 图示

```
                X (输入)
                │
    ┌───────────┼───────────┬───────────┐
    │           │           │           │
    ▼           ▼           ▼           ▼
┌───────┐   ┌───────┐   ┌───────┐   ┌───────┐
│Head 1 │   │Head 2 │   │Head 3 │   │Head h │
│ Q₁K₁V₁│   │ Q₂K₂V₂│   │ Q₃K₃V₃│   │ QₕKₕVₕ│
└───┬───┘   └───┬───┘   └───┬───┘   └───┬───┘
    │           │           │           │
    ▼           ▼           ▼           ▼
 Attention   Attention   Attention   Attention
    │           │           │           │
    └───────────┴───────────┴───────────┘
                      │
                      ▼
                 Concatenate
                      │
                      ▼
              Linear (W^O)
                      │
                      ▼
                   Output
```

---

## 四、代码实现

### 4.1 PyTorch 实现

```python
import torch
import torch.nn as nn
import math

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 每个头的维度

        # Q, K, V 的线性变换
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)

        # 输出的线性变换
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.shape

        # Step 1: 线性变换得到 Q, K, V
        Q = self.W_q(x)  # (batch, seq_len, d_model)
        K = self.W_k(x)
        V = self.W_v(x)

        # Step 2: 重塑为多头形式
        # (batch, seq_len, d_model) -> (batch, num_heads, seq_len, d_k)
        Q = Q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        # Step 3: 计算注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # Step 4: 应用 mask（可选，用于屏蔽 padding 或未来信息）
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        # Step 5: Softmax 归一化
        attention_weights = torch.softmax(scores, dim=-1)

        # Step 6: 加权求和
        output = torch.matmul(attention_weights, V)  # (batch, num_heads, seq_len, d_k)

        # Step 7: 拼接多头
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        # Step 8: 最终线性变换
        output = self.W_o(output)

        return output, attention_weights
```

### 4.2 使用示例

```python
# 参数设置
d_model = 512
num_heads = 8
seq_len = 10
batch_size = 32

# 创建模型
mha = MultiHeadAttention(d_model, num_heads)

# 模拟输入
x = torch.randn(batch_size, seq_len, d_model)

# 前向传播
output, attention_weights = mha(x)

print(f"输入形状: {x.shape}")           # (32, 10, 512)
print(f"输出形状: {output.shape}")      # (32, 10, 512)
print(f"注意力权重形状: {attention_weights.shape}")  # (32, 8, 10, 10)
```

---

## 五、关键技术点

### 5.1 缩放因子 sqrt(d_k)

```
为什么要除以 sqrt(d_k)？

原因：
1. 点积 Q·K^T 的值随 d_k 增大而增大
2. 值太大会导致 softmax 输出接近 one-hot
3. one-hot 导致梯度很小，训练困难

解决：
- 除以 sqrt(d_k) 使方差稳定在 1 左右
- 保证 softmax 有合理的梯度
```

### 5.2 为什么要多头？

```
| 单头                           | 多头                              |
|--------------------------------|-----------------------------------|
| 只能学一种关注模式             | 可以学多种关注模式                |
| 表达能力有限                   | 表达能力更强                      |
| 所有信息混在一起               | 不同头关注不同子空间              |

多头的好处：
1. 并行学习多种关系（语法、语义、指代等）
2. 增加模型表达能力
3. 不同头可以关注不同位置
```

### 5.3 参数量分析

```
单头自注意力参数：
- W_Q: (d_model, d_k)
- W_K: (d_model, d_k)
- W_V: (d_model, d_v)
- W_O: (d_v, d_model)

多头自注意力参数（h 个头，d_k = d_model / h）：
- W_Q: (d_model, d_model)  # 一次性生成所有头的 Q
- W_K: (d_model, d_model)
- W_V: (d_model, d_model)
- W_O: (d_model, d_model)

总参数量：4 * d_model^2（单头和多头一样！）
```

---

## 六、面试常见问题

### Q1: Self-Attention 的时间复杂度是多少？

```
时间复杂度: O(n² * d)

其中:
- n = 序列长度
- d = 向量维度

分析:
1. Q @ K^T: O(n * d) * O(d * n) = O(n² * d)
2. Softmax: O(n²)
3. @ V: O(n² * d)

瓶颈: 序列长度 n 的平方，所以 Transformer 对长序列不友好
```

### Q2: 为什么用点积而不是加法？

```
| 方法              | 复杂度        | 效果           |
|-------------------|---------------|----------------|
| 点积 (Dot)        | O(d)         | 更好，可矩阵加速 |
| 加法 (Additive)   | O(d)         | 较慢           |

原因:
1. 点积可以用矩阵乘法并行加速
2. 实践中点积效果相当或更好
3. 加法注意力需要额外的 MLP
```

### Q3: Multi-Head 比 Single-Head 好在哪里？

```
1. 多个子空间：不同头学习不同的表示
2. 并行关系：同时捕获多种语义关系
3. 更丰富：Concat 后信息更丰富
4. 参数不增：总参数量相同
```

### Q4: Transformer 为什么比 RNN 好？

```
| 特性            | RNN                    | Transformer              |
|-----------------|------------------------|--------------------------|
| 并行性          | 串行，无法并行         | 完全并行                 |
| 长距离依赖      | 梯度消失/爆炸          | 直接连接，O(1) 距离      |
| 时间复杂度      | O(n * d²)              | O(n² * d)                |
| 短序列          | 更快                   | 稍慢（n² 开销）          |
| 长序列          | 慢且效果差             | 快但内存大               |
```

---

## 七、总结

```
┌─────────────────────────────────────────────────────────────────┐
│                    多头自注意力机制总结                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  核心公式：                                                      │
│  Attention(Q,K,V) = softmax(QK^T / √d_k) V                      │
│                                                                 │
│  关键组件：                                                      │
│  ├── Query (Q): "我在找什么"                                    │
│  ├── Key (K): "我是什么特征"                                    │
│  ├── Value (V): "我的内容"                                      │
│  └── Multi-Head: 多组 Q,K,V 学习不同模式                        │
│                                                                 │
│  优点：                                                          │
│  ├── 并行计算（不像 RNN 串行）                                  │
│  ├── 长距离依赖直接连接                                         │
│  └── 多头学习多种关系                                           │
│                                                                 │
│  复杂度：O(n² * d)，对长序列不友好                              │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## 八、延伸阅读

| 主题 | 说明 |
|------|------|
| **位置编码** | 因为自注意力没有顺序概念，需要额外加入位置信息 |
| **Masked Attention** | 解码器中屏蔽未来信息，防止"偷看" |
| **Cross Attention** | Q 来自解码器，K,V 来自编码器（用于 Seq2Seq） |
| **Flash Attention** | 优化的注意力实现，减少显存占用 |
| **Sparse Attention** | 稀疏注意力，降低 O(n²) 复杂度 |

---

*笔记完成 - 祝面试顺利！*
