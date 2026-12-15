# OSCAR 注意力旋转量化算法 量化术语百科词条

> **词条类别**：[离群值抑制算法](../README.md#1-离群值抑制算法)<br>
> **英文名称**：OSCAR<br>
> **应用领域**：大语言模型量化压缩、Attention 激活离群值抑制

---

## 1. 概述

OSCAR 是一种面向 Attention 的数据驱动旋转算法。它从校准数据中分别拟合 Query/Key 共享的旋转矩阵 $R_{QK}$ 和 Value 的旋转矩阵 $R_V$：前者用于平滑 Q/K 激活，后者用于平滑 V 激活，并在注意力输出端用 $R_V^T$ 还原。与固定 Hadamard 旋转不同，OSCAR 的旋转矩阵由当前模型、当前层的真实激活统计决定，属于离线标定、在线应用的旋转方案。

---

## 2. 词条介绍

大语言模型的 Attention 激活在通道维度上存在明显离群值。直接对 Q/K/V 做低比特量化时，少数大幅值通道会抬高整体缩放因子，导致其余通道的有效量化精度下降。OSCAR 通过正交旋转重新分配通道能量，使旋转后的激活更接近量化器友好的分布；由于旋转矩阵正交，Attention 的数学关系可以在旋转前后保持等价。

### 2.1 核心思想

OSCAR 对两类激活分别建模：

1. **Q/K 共享旋转**：对 Query 激活的协方差做特征分解，得到 $R_{QK}$。同一层内 K 使用与 Q 相同的旋转，因此 Q 与 K 的内积关系仍然成立。
2. **V 旋转**：V 的统计不是简单协方差，而是按 Attention 分数加权的协方差；对加权协方差做特征分解得到 $R_V$。

应用时：

```text
Q'  = Q  @ R_QK
K'  = K  @ R_QK
V'  = V  @ R_V
O'  = O  @ R_V^T
```

其中 $O$ 为 Attention 输出。V 旋转与 O 逆旋转成对出现，保证输出等价。

### 2.2 工作机制

OSCAR 分为标定和应用两个阶段。

**标定阶段**：

- 在 Attention 的 RoPE 之后、KV Cache 写入之前采集 Q/K/V 激活；
- 对 Q 协方差计算 $R_{QK}$；
- 对按 Attention 分数加权的 V 协方差计算 $R_V$；
- 旋转矩阵可组合特征向量基、Hadamard 矩阵和 bit-reversal 置换，默认组合为 `r_h_pbr`。

**应用阶段**：

- 在对应层创建 `q_rot`、`k_rot`、`v_rot`、`o_rot` 挂点；
- 标定时挂点为 identity，只负责观测；
- 标定完成后，挂点被替换为在线旋转模块；需要折叠时改为把旋转写进相邻 Linear 权重，此时挂点保持 identity；
- 推理时 Q/K/V/O 按上述公式执行。

### 2.3 数学描述

设 Query 激活按 head 展平后的协方差为：

$$
\Sigma_Q = \frac{1}{N}\sum_{i=1}^{N} q_i q_i^T
$$

对 $\Sigma_Q$ 做特征分解：

$$
\Sigma_Q = U \Lambda U^T
$$

则：

$$
R_{QK} = U \cdot H \cdot P_{br}
$$

其中 $H$ 为 Hadamard 矩阵，$P_{br}$ 为 bit-reversal 置换矩阵；默认组合为 `r_h_pbr`，也可使用 `plain`、`r_h`、`pbr`、`h_pbr` 等组合。

Value 侧使用 Attention 分数加权协方差：

$$
\Sigma_V = \frac{1}{N}\sum_{i=1}^{N} w_i v_i v_i^T
$$

其中 $w_i$ 由该 token 的 Attention 分数决定。对 $\Sigma_V$ 做同样的特征分解与组合，得到 $R_V$。

正交性保证：

$$
R R^T = I
$$

因此 Q/K 内积和 V/O 往返在数学上保持等价。

### 2.4 与 QuaRot 的区别

| 维度 | QuaRot | OSCAR |
| :--- | :--- | :--- |
| 旋转来源 | 固定 Hadamard/随机符号 | 校准数据拟合 |
| Q/K 旋转 | 通常使用统一旋转 | Q/K 共享 $R_{QK}$，由 Q 统计决定 |
| V 旋转 | 固定旋转或融合到权重 | 按 Attention 分数加权的 V 协方差拟合 |
| 主要目标 | 平滑激活离群值 | 针对 Attention Q/K/V 的量化友好旋转 |
| 应用方式 | 离线融合 + 在线旋转 | 在线挂点替换，或折叠到 Linear |

### 2.5 适用场景

- Attention 激活存在明显通道离群、低比特量化精度不足的模型；
- 模型 adapter 能够提供 Attention 层结构、挂点位置和旋转安装/折叠信息；
- 需要比固定 Hadamard 更贴合当前模型统计分布的旋转方案。

### 2.6 使用限制

- OSCAR 依赖校准数据；校准数据分布应与推理场景接近。
- 必须由模型 adapter 实现 `OscarInterface`，声明每层的旋转、挂点和应用点。
- 在线旋转要求推理链能够识别并加载 `q_rot`、`k_rot`、`v_rot`、`o_rot` 张量。
- 旋转不能破坏 KV Cache 与量化的先后关系；当前实现把旋转放在 Cache 写入之前，避免 Cache 量化后观测口径不一致。
- 正交性必须校验：$R R^T$ 偏离单位阵过大时，旋转会引入数值误差。

---

## 3. 关联词条

- [QuaRot](../quarot/term_quarot.md)：固定正交旋转方案，OSCAR 的对比算法。
- [Adapt Rotation](../adapt_rotation/term_adapt_rotation.md)：同样使用数据驱动旋转，但优化目标不同。
- [FA3 Quant](../fa3_quant/term_fa3_quant.md)：可与 OSCAR 组合，用于 Attention 激活量化。
- [KVCache Quant](../kvcache_quant/term_kvcache_quant.md)：与 OSCAR 的 Cache 顺序相关，组合时需确认旋转与 Cache 量化的先后关系。
- [Linear Quant](../linear_quant/term_linear_quant.md)：OSCAR 通常作为线性量化的前置旋转步骤。

---

## 4. 参考文档

1. 《[OSCAR 使用指南](./usage_oscar.md)》
2. 《[OSCAR 配置说明](../../../api_reference/config/processor/oscar.md)》
