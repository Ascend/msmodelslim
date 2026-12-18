# PRQuant 置换残差量化算法

## 1. 定义

PRQuant（Permutation Residual Quantization，置换残差量化）是无需训练的后训练量化（PTQ）方法，面向稠密 FFN 和 MoE 专家的 down-projection。它结合通道缩放、通道置换和离线权重残差补偿，将难量化通道集中到连续尾部。

算法来源：[PRQuant: Permutation Residual Quantization for Low-Overhead Inference](https://arxiv.org/abs/2609.22106)。

第 2 节介绍论文中的算法原理，第 3 节说明仓库实现流程。仓库复用已有的 FlexSmooth 处理器执行 PRQuant 的通道平滑，再由 `prquant` 处理器执行通道置换和残差量化。配置方法见 [PRQuant 使用指南](usage_prquant.md)。

## 2. 算法原理

### 2.1 离线缩放与通道置换

设 Z 为校准集收集的门控 FFN 中间激活，W 为 down-projection 权重，alpha 为缩放强度。AWQ-style 通道缩放的尺度向量及对角矩阵定义为：

$$
s_{\alpha,j} = \left(\max_t |Z_{t,j}|\right)^\alpha,
\qquad D_\alpha = \operatorname{diag}(s_\alpha).
$$

对缩放权重的逐列 MXFP4 量化误差进行评分，选择误差最大的 k 个输入通道。用置换矩阵 P 将这些通道移到连续尾部：

$$
\widetilde Z = Z D_\alpha^{-1}P,
\qquad \widetilde W = W D_\alpha P.
$$

缩放与通道置换可以离线融合到相邻投影：

$$
\widetilde W_{up}=P^\top D_\alpha^{-1}W_{up},
\qquad \widetilde W_{gate}=P^\top W_{gate}.
$$

上述浮点变换保持门控 FFN 运算等价；量化之后仍存在近似误差。通道置换将补偿通道组织为连续尾部，使推理时能够连续访问对应激活。

### 2.2 离线残差增广与单次 GEMM

令 Q 表示 MXFP4 量化后反量化算子，tail 表示最后 k 个通道。尾部的静态权重残差定义为：

$$
R_W=\widetilde W_{tail}-Q(\widetilde W_{tail}),
$$

将尾部激活与残差权重分别沿输入维度拼接，得到增广量化计算：

$$
\widehat Y = Q([\widetilde Z,\widetilde Z_{tail}])
             Q([\widetilde W,R_W])^\top.
$$

这将主计算与残差补偿合并为一次增广 MXFP4 GEMM，归约维度由 C 增至 C+k。残差在离线阶段计算，不需要在线构造输入相关的激活残差。以增广输出相对原始浮点输出的归一化重建误差为目标，选择误差最小的 alpha。

### 2.3 尾部激活构造

尾部激活可通过以下两种方式构造：

- **在线复制**：复用连续尾部激活。将激活量化一次，再复制尾部量化值及其 block scale；与增广后量化等价需要尾部和拼接边界按 MXFP4 block 对齐，并保留原 scale。
- **离线复制**：在变换后的 up/gate 投影中复制尾部输出通道，由生产者直接产生增广激活。

仓库的 `export_mode` 指定导出布局。`export_mode: dual_branch`（默认）分别保存主权重 Q1 和非空残差权重 Q2，推理端从已量化输入中取连续尾部供残差分支使用。`export_mode: expanded` 对应上述离线复制路径，将 Q1 和 Q2 拼成增广权重，由扩展后的 `up_proj` 和 `gate_proj` 直接生成增广激活。

## 3. 仓库实现流程

1. 在 `spec.process` 中先执行 `flex_smooth_quant`。FlexSmooth 收集校准激活、计算尺度并执行 PRQuant 的通道平滑。
2. PRQuant 读取当前 `down_proj` 权重，按列分块计算 FP32 平均绝对值，选出全局 top-k 通道并置换到连续尾部。
3. 量化置换后的完整权重得到 Q1。有补偿通道时，计算尾部权重与 Q1 对应反量化值之差，并量化该残差得到 Q2。
4. 按 `export_mode` 导出。`dual_branch` 分别保存 Q1 和非空 Q2。`expanded` 将两支拼成增广权重，并扩展相邻的 `gate_proj` 和 `up_proj`。

## 4. 适用范围

PRQuant 面向门控 FFN 的 down-projection，适用于稠密模型和 MoE 专家结构。相邻 up-projection 和 gate-projection 用于融合通道尺度与通道置换，残差补偿集中在 down-projection 的选定输入通道上。

尾部宽度 k 决定补偿容量及增广计算开销。部署时应结合模型精度、输入维度和 MXFP4 block 对齐要求选择尾部宽度。参数与操作说明见[配置参考](../../../api_reference/config/processor/prquant.md)和[使用指南](usage_prquant.md)。

## 5. 关联文档与参考资料

- [PRQuant 使用指南](usage_prquant.md)
- [PRQuant 配置说明](../../../api_reference/config/processor/prquant.md)
- [SmoothQuant](../smooth_quant/term_smooth_quant.md)：相关通道缩放方法。
- Peiran Wang 等，[*PRQuant: Permutation Residual Quantization for Low-Overhead Inference*](https://arxiv.org/abs/2609.22106)，arXiv:2609.22106v2，2026，第 4 节及 Algorithm 1。
