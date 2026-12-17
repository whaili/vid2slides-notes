[← 返回总目录](https://github.com/whaili/vid2slides-notes/blob/main/README.md)

# 大模型训练全过程及其基本原理

- **来源平台**：douyin
- **原视频链接**：https://www.douyin.com/video/7715484215546063731
- **页面统计**：原始识别 121 页 → 精选核心 **52 页**
- **发布日期**：2026-12-17

## 📑 本篇目录

- [一、整体认知](#一整体认知)
- [二、预训练与缩放定律](#二预训练与缩放定律)
- [三、预训练与缩放定律](#三预训练与缩放定律)
- [四、指令微调与低秩适配](#四指令微调与低秩适配)
- [五、人类友好对齐](#五人类友好对齐)
- [六、人类偏好对齐](#六人类偏好对齐)
- [七、强化推理与思考](#七强化推理与思考)
- [八、强化推理与慢思考](#八强化推理与慢思考)
- [九、全景总结](#九全景总结)

---

## 一、整体认知

### 1. 大模型训练总览（`00:04`，原第 1 页）

> 从机械模仿到推理，概括大语言模型完整训练流程与阶段划分。

![大模型训练总览](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_001_00m04s.webp)

### 2. 下一词预测公式（`00:24`，原第 3 页）

> 用条件概率表示大模型逐词预测下一个词的核心训练目标。

![下一词预测公式](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_002_00m24s.webp)

### 3. 完整训练流程图（`00:58`，原第 7 页）

> 串联预训练、监督微调、奖励建模与强化学习等关键训练阶段。

![完整训练流程图](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_003_00m58s.webp)

### 4. 后训练阶段概览（`01:56`，原第 12 页）

> 说明预训练之后还需经过 SFT、奖励建模与 RLHF/DPO 等后训练阶段。

![后训练阶段概览](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_004_01m56s.webp)

### 5. 监督指令微调（`02:24`，原第 15 页）

> 定义监督指令微调 SFT：用指令-回答数据让模型学会按指令作答。

![监督指令微调](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_005_02m24s.webp)

### 6. SFT损失掩码机制（`02:34`，原第 16 页）

> SFT 只对标准回答部分计算预测损失，避免学习用户提示词。

![SFT损失掩码机制](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_006_02m34s.webp)

### 7. RLHF与DPO对齐（`02:56`，原第 20 页）

> 展示基于奖励模型的 RLHF 流程，并对比 DPO 等偏好对齐方法。

![RLHF与DPO对齐](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_007_02m56s.webp)

### 8. 奖励模型排序（`03:26`，原第 24 页）

> 用人类偏好比较 A/B 回答，训练奖励模型为回答质量打分排序。

![奖励模型排序](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_008_03m26s.webp)

### 9. 强化学习优化（`03:28`，原第 25 页）

> 在奖励模型引导下进行策略优化，提升模型回答的偏好得分。

![强化学习优化](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_009_03m28s.webp)

### 10. 三阶段训练总结（`04:06`，原第 28 页）

> 总结预训练、SFT 与 RLHF/DPO 三阶段的后训练整体路线。

![三阶段训练总结](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_010_04m06s.webp)

## 二、预训练与缩放定律

### 1. 预训练数据来源（`04:48`，原第 30 页）

> 介绍网页、书籍、论文与代码等预训练语料的来源与组成。

![预训练数据来源](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_011_04m48s.webp)

### 2. Token编号化处理（`05:04`，原第 32 页）

> 模型先将文本切分为 token，并映射成整数编号后才能训练。

![Token编号化处理](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_012_05m04s.webp)

### 3. 自回归概率分解（`05:24`，原第 33 页）

> 用链式法则将整段文本概率分解为逐 token 条件概率的乘积。

![自回归概率分解](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_013_05m24s.webp)

### 4. 自注意力计算（`05:32`，原第 34 页）

> 展示 Transformer 每层自注意力中 Q/K/V 的计算与信息聚合过程。

![自注意力计算](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_014_05m32s.webp)

### 5. 因果注意力掩码（`05:42`，原第 35 页）

> 通过因果掩码限制每个位置只能看到当前及之前的 token，防止信息泄漏。

![因果注意力掩码](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_015_05m42s.webp)

### 6. 交叉熵损失函数（`05:52`，原第 36 页）

> 给出预训练阶段最大化似然对应的交叉熵损失函数。

![交叉熵损失函数](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_016_05m52s.webp)

## 三、预训练与缩放定律

### 1. 高质量数据稀缺性（`06:30`，原第 38 页）

> 说明预训练所需的高质量文本数据占比很低、获取困难。

![高质量数据稀缺性](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_017_06m30s.webp)

### 2. 缩放定律拟合公式（`07:06`，原第 42 页）

> 给出参数N与数据D的幂律损失公式L(N,D)=E+A/N^α+B/D^β。

![缩放定律拟合公式](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_018_07m06s.webp)

### 3. 训练算力估算公式（`08:06`，原第 44 页）

> 说明模型参数量N与训练token数D对应算力约C≈6ND。

![训练算力估算公式](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_019_08m06s.webp)

### 4. ZeRO分布式训练架构（`08:54`，原第 46 页）

> 展示数据并行与ZeRO、流水线并行、张量并行的结合方式。

![ZeRO分布式训练架构](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_020_08m54s.webp)

### 5. 流水线并行调度示意（`09:18`，原第 48 页）

> 用彩色时间块说明流水线并行中多阶段微批次的执行与排空。

![流水线并行调度示意](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_021_09m18s.webp)

### 6. MoE专家汇总架构（`09:30`，原第 49 页）

> 展示token路由到多个专家后经高速互联汇总结果的MoE结构。

![MoE专家汇总架构](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_022_09m30s.webp)

### 7. 预训练到后训练路线图（`09:40`，原第 51 页）

> 梳理从基座模型到后训练两阶段的整体流程与关键步骤。

![预训练到后训练路线图](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_023_09m40s.webp)

## 四、指令微调与低秩适配

### 1. 指令微调数据构造（`10:00`，原第 53 页）

> 说明高质量指令微调数据集的构成与构造方式。

![指令微调数据构造](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_024_10m00s.webp)

### 2. SFT损失函数（`10:26`，原第 54 页）

> 给出指令微调损失L_SFT并对回复部分计算交叉熵。

![SFT损失函数](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_025_10m26s.webp)

### 3. 预训练与SFT目标对比（`10:42`，原第 55 页）

> 对比预训练与SFT的损失公式，说明概率空间中的分布对齐。

![预训练与SFT目标对比](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_026_10m42s.webp)

### 4. LoRA低秩适配概念（`11:26`，原第 59 页）

> 通过冻结原模型并加入低秩矩阵，实现参数高效微调。

![LoRA低秩适配概念](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_027_11m26s.webp)

### 5. LoRA低秩分解（`12:26`，原第 63 页）

> 将ΔW分解为B×A两个小矩阵，显著降低可训练参数量。

![LoRA低秩分解](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_028_12m26s.webp)

### 6. LoRA更新公式（`12:56`，原第 64 页）

> 给出W'=W+BA的低秩更新形式及A/B初始化策略。

![LoRA更新公式](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_029_12m56s.webp)

### 7. LoRA权重合并（`14:18`，原第 70 页）

> 说明推理时可将BA合并回原权重W，保持推理无额外开销。

![LoRA权重合并](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_030_14m18s.webp)

## 五、人类友好对齐

### 1. 人类友好对齐流程（`15:24`，原第 71 页）

> 展示监督微调、奖励模型与强化学习组成的人类对齐三阶段。

![人类友好对齐流程](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_031_15m24s.webp)

### 2. 奖励模型训练示意（`15:30`，原第 72 页）

> 用优质/劣质回答对比说明奖励模型如何学习人类偏好。

![奖励模型训练示意](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_032_15m30s.webp)

## 六、人类偏好对齐

### 1. DPO路线与RLHF总览（`15:50`，原第 73 页）

> 梳理偏好数据经奖励模型和PPO，再到DPO直接优化的整体路线。

![DPO路线与RLHF总览](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_033_15m50s.webp)

### 2. 偏好概率公式（`16:48`，原第 77 页）

> 用sigmoid建模成对回答的偏好概率P(y_w≻y_l)。

![偏好概率公式](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_034_16m48s.webp)

### 3. 奖励模型损失公式（`17:06`，原第 78 页）

> 对偏好对取负对数似然来训练奖励模型。

![奖励模型损失公式](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_035_17m06s.webp)

### 4. 奖励黑客概念（`17:52`，原第 81 页）

> 奖励模型被过度优化时，模型会钻评分漏洞获取高分。

![奖励黑客概念](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_036_17m52s.webp)

### 5. KL正则强化学习目标（`18:26`，原第 82 页）

> 给出带KL约束的奖励最大化目标公式。

![KL正则强化学习目标](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_037_18m26s.webp)

### 6. DPO与RLHF流程对比（`19:24`，原第 88 页）

> DPO省去奖励模型和PPO循环，直接优化语言模型。

![DPO与RLHF流程对比](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_038_19m24s.webp)

### 7. 最优策略解析式（`19:54`，原第 90 页）

> 推导出最优策略正比于参考策略乘以奖励指数项。

![最优策略解析式](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_039_19m54s.webp)

### 8. 奖励函数反解公式（`20:42`，原第 91 页）

> 将最优策略反解为奖励函数，为DPO替换奖励项做铺垫。

![奖励函数反解公式](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_040_20m42s.webp)

### 9. DPO最终损失公式（`21:22`，原第 93 页）

> 用偏好对的对数概率比构造DPO损失，直接优化策略。

![DPO最终损失公式](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_041_21m22s.webp)

## 七、强化推理与思考

### 1. 后训练阶段路线图（`21:36`，原第 94 页）

> 展示预训练后经SFT、RLHF或DPO偏好对齐及强化推理的路线。

![后训练阶段路线图](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_042_21m36s.webp)

### 2. 可验证奖励与GRPO（`23:04`，原第 100 页）

> 介绍RLVR可验证奖励强化学习与GRPO的核心定位。

![可验证奖励与GRPO](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_043_23m04s.webp)

### 3. GRPO优势与PPO改进（`23:12`，原第 101 页）

> 用组内相对优势替代传统PPO价值网络，降低训练难度。

![GRPO优势与PPO改进](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_044_23m12s.webp)

### 4. 组采样与奖励计算（`24:22`，原第 106 页）

> 同一问题采样多条思维链，并按可验证结果计算奖励。

![组采样与奖励计算](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_045_24m22s.webp)

### 5. GRPO组内标准化（`25:00`，原第 108 页）

> 用同组回答的平均奖励作基线，构造相对优势。

![GRPO组内标准化](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_046_25m00s.webp)

## 八、强化推理与慢思考

### 1. 组内优势归一化（`25:32`，原第 109 页）

> 用组内均值与标准差对奖励做归一化，计算每个回答的相对优势值。

![组内优势归一化](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_047_25m32s.webp)

### 2. 优势函数计算公式（`25:34`，原第 110 页）

> 给出第i个回答优势 A_i 的标准化公式，用于衡量回答相对组内平均的好坏。

![优势函数计算公式](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_048_25m34s.webp)

### 3. PPO与GRPO对比（`26:08`，原第 112 页）

> 对比PPO与GRPO的结构差异，GRPO省去Critic并降低训练显存占用近一半。

![PPO与GRPO对比](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_049_26m08s.webp)

### 4. GRPO目标函数公式（`26:38`，原第 113 页）

> 给出GRPO目标函数，包含策略比率裁剪、优势加权与KL惩罚项。

![GRPO目标函数公式](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_050_26m38s.webp)

## 九、全景总结

### 1. 对齐的波峰与波谷（`28:26`，原第 119 页）

> 用概率分布图说明对齐训练需保留有用回答、压低幻觉与不当回答。

![对齐的波峰与波谷](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_051_28m26s.webp)

### 2. 完整训练链路总结（`28:56`，原第 120 页）

> 总览预训练、SFT、偏好对齐、强化推理四阶段，并提示开源报告中的设计取舍。

![完整训练链路总结](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7715484215546063731/slides/slide_052_28m56s.webp)

---

[← 返回总目录](https://github.com/whaili/vid2slides-notes/blob/main/README.md)
