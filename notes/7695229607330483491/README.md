[← 返回总目录](https://github.com/whaili/vid2slides-notes/blob/main/README.md)

# 深度学习课程内容串联与学习路径

- **来源平台**：douyin
- **原视频链接**：https://www.douyin.com/video/7695229607330483491
- **页面统计**：原始识别 44 页 → 精选核心 **26 页**
- **发布日期**：2026-12-17

## 📑 本篇目录

- [一、课程导览](#一课程导览)
- [二、基础概念与训练](#二基础概念与训练)
- [三、模型稳定训练与优化](#三模型稳定训练与优化)
- [四、计算机视觉 CNN](#四计算机视觉-cnn)
- [五、NLP 与序列模型](#五nlp-与序列模型)
- [六、Transformer 与大模型](#六transformer-与大模型)
- [七、大模型训练](#七大模型训练)
- [八、学习路径](#八学习路径)
- [九、课程推荐](#九课程推荐)

---

## 一、课程导览

### 1. 深度学习课程总结封面（`00:04`，原第 1 页）

> 课程总结封面页，点明核心知识点梳理与学习路径主题。

![深度学习课程总结封面](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7695229607330483491/slides/slide_001_00m04s.webp)

### 2. 深度学习课程六大模块目录（`01:46`，原第 2 页）

> 展示基础概念与训练、稳定训练与优化、CNN、NLP序列模型、Transformer大模型及入门路径六大章节全景。

![深度学习课程六大模块目录](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7695229607330483491/slides/slide_002_01m46s.webp)

## 二、基础概念与训练

### 1. 激活函数作用与常见函数对比（`05:40`，原第 4 页）

> 对比有无激活函数的线性/非线性区别，并给出ReLU、Sigmoid、Tanh、GELU、SiLU的曲线、公式与特点。

![激活函数作用与常见函数对比](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7695229607330483491/slides/slide_003_05m40s.webp)

### 2. 损失函数原理与MSE/交叉熵公式（`06:30`，原第 6 页）

> 说明损失函数衡量预测误差的作用，列出MSE与交叉熵公式及损失驱动梯度更新的训练闭环。

![损失函数原理与MSE/交叉熵公式](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7695229607330483491/slides/slide_004_06m30s.webp)

### 3. 反向传播与链式法则推导（`07:20`，原第 8 页）

> 拆解前向传播、反向传播与多层链式法则求导过程，展示误差如何逐层计算各参数梯度。

![反向传播与链式法则推导](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7695229607330483491/slides/slide_005_07m20s.webp)

### 4. 梯度下降原理与参数更新公式（`09:04`，原第 10 页）

> 图解沿负梯度方向寻优的直观过程，给出核心更新公式并对比学习率过小、合适与过大的收敛效果。

![梯度下降原理与参数更新公式](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7695229607330483491/slides/slide_006_09m04s.webp)

### 5. 六大主流优化器原理与公式对比（`12:06`，原第 12 页）

> 横向对比SGD、Momentum、AdaGrad、RMSProp、Adam与AdamW的优化轨迹、核心公式及优缺点。

![六大主流优化器原理与公式对比](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7695229607330483491/slides/slide_007_12m06s.webp)

### 6. 学习率作用与常见调度策略（`15:02`，原第 13 页）

> 说明学习率控制更新步长的核心思想，对比Warmup、Step Decay与Cosine Annealing等调度曲线。

![学习率作用与常见调度策略](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7695229607330483491/slides/slide_008_15m02s.webp)

## 三、模型稳定训练与优化

### 1. 参数初始化原理与Xavier/He方法（`17:08`，原第 15 页）

> 解释不能全零初始化及权重尺度失衡的原因，总结Xavier/Glorot、He/Kaiming及偏置初始化方法。

![参数初始化原理与Xavier/He方法](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7695229607330483491/slides/slide_009_17m08s.webp)

### 2. 归一化原理与BN/LN/RMSNorm对比（`18:30`，原第 16 页）

> 说明归一化稳定特征分布的作用，对比BatchNorm、LayerNorm、RMSNorm的计算维度及加速收敛效果。

![归一化原理与BN/LN/RMSNorm对比](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7695229607330483491/slides/slide_010_18m30s.webp)

### 3. 过拟合与模型泛化能力图解（`19:32`，原第 17 页）

> 通过训练与验证损失曲线及欠拟合、合适、过拟合可视化案例，揭示模型容量与泛化能力的权衡本质。

![过拟合与模型泛化能力图解](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7695229607330483491/slides/slide_011_19m32s.webp)

### 4. L1/L2正则化与Weight Decay对比（`21:30`，原第 18 页）

> 对比L1稀疏惩罚、L2权重衰减与Weight Decay的公式、权重矩阵变化及在SGD与AdamW中的关系。

![L1/L2正则化与Weight Decay对比](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7695229607330483491/slides/slide_012_21m30s.webp)

### 5. Dropout训练与推理机制解析（`22:18`，原第 19 页）

> 对比训练时随机失活神经元与推理时使用完整网络缩放权重的过程，阐明其防止特征共适应的原理。

![Dropout训练与推理机制解析](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7695229607330483491/slides/slide_013_22m18s.webp)

## 四、计算机视觉 CNN

### 1. CNN四大核心归纳偏置思想（`24:50`，原第 20 页）

> 图解卷积神经网络的局部性、参数共享、平移等变性与层次组合四大核心设计思想。

![CNN四大核心归纳偏置思想](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7695229607330483491/slides/slide_014_24m50s.webp)

### 2. 图像经过CNN的完整前向流程（`26:06`，原第 22 页）

> 展示图像经卷积、池化逐层提取边缘、纹理、局部部件到高层语义特征并完成分类的端到端流程。

![图像经过CNN的完整前向流程](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7695229607330483491/slides/slide_015_26m06s.webp)

## 五、NLP 与序列模型

### 1. NLP技术架构演进脉络总览（`27:18`，原第 24 页）

> 串联规则统计、Word2Vec、RNN/LSTM/GRU、Seq2Seq+Attention、Transformer到大模型的演进路线。

![NLP技术架构演进脉络总览](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7695229607330483491/slides/slide_016_27m18s.webp)

### 2. Token化、Embedding与位置编码（`28:48`，原第 25 页）

> 说明文本转为Token ID、查表映射为语义稠密向量Embedding以及注入位置信息的完整过程。

![Token化、Embedding与位置编码](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7695229607330483491/slides/slide_017_28m48s.webp)

### 3. RNN时间展开与长距离依赖局限（`30:42`，原第 27 页）

> 展示RNN按时间步共享参数传递隐藏状态的结构，并直观说明早期信息随序列变长而衰减的问题。

![RNN时间展开与长距离依赖局限](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7695229607330483491/slides/slide_018_30m42s.webp)

### 4. Seq2Seq编码器-解码器架构（`32:40`，原第 29 页）

> 展示Encoder将变长输入压缩为上下文向量再由Decoder生成变长输出的机制，指出固定向量信息瓶颈。

![Seq2Seq编码器-解码器架构](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7695229607330483491/slides/slide_019_32m40s.webp)

### 5. 注意力机制解决Seq2Seq信息瓶颈（`34:22`，原第 31 页）

> 对比有无Attention的解码方式，展示解码每一步动态计算权重并直接聚焦输入关键位置的过程。

![注意力机制解决Seq2Seq信息瓶颈](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7695229607330483491/slides/slide_020_34m22s.webp)

## 六、Transformer 与大模型

### 1. Self-Attention的Q/K/V直观计算流程（`36:02`，原第 33 页）

> 以具体句子为例，分步演示词向量线性映射为Q/K/V、计算相关性权重并加权聚合Value的机制。

![Self-Attention的Q/K/V直观计算流程](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7695229607330483491/slides/slide_021_36m02s.webp)

### 2. Self-Attention矩阵并行计算公式（`37:00`，原第 34 页）

> 给出Q/K/V矩阵投影、缩放点积注意力分数、Softmax归一化与加权输出Z的完整矩阵公式与维度变化。

![Self-Attention矩阵并行计算公式](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7695229607330483491/slides/slide_022_37m00s.webp)

### 3. BERT、T5与GPT三大架构全面对比（`39:42`，原第 35 页）

> 系统对比Encoder-only、Encoder-Decoder与Decoder-only的注意力方向、预训练目标及代表模型。

![BERT、T5与GPT三大架构全面对比](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7695229607330483491/slides/slide_023_39m42s.webp)

## 七、大模型训练

### 1. 大模型训练三阶段全景流程（`41:42`，原第 38 页）

> 完整展示预训练、指令微调（SFT）与后训练（RLHF/DPO对齐与能力增强）三个阶段的数据、流程及演进目标。

![大模型训练三阶段全景流程](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7695229607330483491/slides/slide_024_41m42s.webp)

## 八、学习路径

### 1. 深度学习与大模型入门路线图（`44:42`，原第 41 页）

> 给出从Python语法、机器学习、深度学习、CV/NLP到大模型与Agent开发的完整学习路径，强调数学边学边补与工程实践贯穿全程。

![深度学习与大模型入门路线图](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7695229607330483491/slides/slide_025_44m42s.webp)

## 九、课程推荐

### 1. 深度学习与大模型经典课程推荐（`46:28`，原第 43 页）

> 对比推荐CS224N、CS324、CS336及Karpathy手搓nanoGPT四门核心学习资源及其侧重点。

![深度学习与大模型经典课程推荐](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7695229607330483491/slides/slide_026_46m28s.webp)

---

[← 返回总目录](https://github.com/whaili/vid2slides-notes/blob/main/README.md)
