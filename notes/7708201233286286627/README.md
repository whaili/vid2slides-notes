[← 返回总目录](../../README.md)

# 第三章 nano-vllm 源码解读 以约 1200 行的极简推理引擎 nano-vllm 为主线，逐模块读懂连续批处理、PagedAttention、FlashAttention、张量并行与 CUDA Graph 在真实代码里的组织方式

- **来源平台**：douyin
- **原视频链接**：https://www.douyin.com/video/7708201233286286627
- **页面统计**：原始识别 94 页 → 精选核心 **40 页**
- **发布日期**：2026-12-17

## 📑 本篇目录

- [一、封面与路线图](#一封面与路线图)
- [二、1 全景与架构定位](#二1-全景与架构定位)
- [三、2 配置与初始化](#三2-配置与初始化)
- [四、3 模型与核心算子](#四3-模型与核心算子)
- [五、模型与核心算子](#五模型与核心算子)
- [六、KV与块管理](#六kv与块管理)
- [七、调度与连续批处理](#七调度与连续批处理)
- [八、执行引擎与多卡](#八执行引擎与多卡)
- [九、执行器与图优化](#九执行器与图优化)
- [十、全章总结](#十全章总结)

---

## 一、封面与路线图

### 1. nano-vllm 源码解读封面与路线图（`00:06`，原第 1 页）

> 展示约1200行Python极简推理引擎nano-vllm的整体数据流骨架与第3章六大模块学习路线。

![nano-vllm 源码解读封面与路线图](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_001_00m06s.webp)

## 二、1 全景与架构定位

### 1. vLLM、nano-vllm与nanoGPT定位对比（`01:18`，原第 5 页）

> 对比十万行级生产框架、1385行nano-vllm核心特性与教学级nanoGPT，明确其工程裁剪边界。

![vLLM、nano-vllm与nanoGPT定位对比](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_002_01m18s.webp)

### 2. nano-vllm 目录结构与核心源码行数（`02:10`，原第 6 页）

> 梳理engine、layers/models、utils三大目录职责，并列出model_runner等核心文件的代码行数分布。

![nano-vllm 目录结构与核心源码行数](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_003_02m10s.webp)

### 3. 四层架构职责边界与零张量调度层（`03:12`，原第 9 页）

> 清晰划分接口层、引擎层、纯CPU调度层与GPU执行层四层架构及其KV/logits流转关系。

![四层架构职责边界与零张量调度层](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_004_03m12s.webp)

### 4. 请求全链路 step() 六步循环与绝不混批（`04:26`，原第 12 页）

> 完整呈现单次step()从入队、调度、模型执行到后处理的六步闭环，以及Prefill与Decode每轮二选一机制。

![请求全链路 step() 六步循环与绝不混批](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_005_04m26s.webp)

## 三、2 配置与初始化

### 1. example.py 最小调用契约与工程细节（`05:54`，原第 16 页）

> 解析对外API最小调用方式，以及本地权重直读、手动拼接对话模板和纯字典列表返回三处工程细节。

![example.py 最小调用契约与工程细节](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_006_05m54s.webp)

### 2. Config 全局约束与块大小256之谜（`07:00`，原第 20 页）

> 汇总Config核心参数约束，并揭示默认kvcache_block_size=256源于flash_attn底层算子的最小合法值要求。

![Config 全局约束与块大小256之谜](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_007_07m00s.webp)

### 3. SamplingParams 与温度下限断言（`07:42`，原第 21 页）

> 展示采样参数配置、temperature>1e-10防除零断言，以及温度缩放softmax与Gumbel采样公式。

![SamplingParams 与温度下限断言](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_008_07m42s.webp)

### 4. LLMEngine 四步构造与禁用 fork 原因（`08:32`，原第 24 页）

> 拆解LLMEngine初始化四步流程，并解释多卡进程必须使用spawn而非fork以避免CUDA上下文死锁。

![LLMEngine 四步构造与禁用 fork 原因](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_009_08m32s.webp)

### 5. step() 吞吐统计与乱序结果还原（`09:46`，原第 25 页）

> 剖析LLMEngine.step()的吞吐量正负号统计约定，以及按seq_id排序将乱序完成序列还原为原提交顺序的机制。

![step() 吞吐统计与乱序结果还原](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_010_09m46s.webp)

## 四、3 模型与核心算子

### 1. Qwen3DecoderLayer 与残差融合 RMSNorm（`10:40`，原第 27 页）

> 给出DecoderLayer残差直通结构图、RMSNorm数学公式及torch.compile融合残差加法的fp32高精度实现。

![Qwen3DecoderLayer 与残差融合 RMSNorm](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_011_10m40s.webp)

### 2. RoPE 二维旋转公式与 28 层共享设计（`11:42`，原第 28 页）

> 展示RoPE二维旋转变换公式与几何含义，并说明sin/cos缓存预计算表在28层Attention间共享的工程细节。

![RoPE 二维旋转公式与 28 层共享设计](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_012_11m42s.webp)

### 3. MergedColumnParallelLinear 与 SwiGLU 融合（`12:16`，原第 29 页）

> 对比两次小GEMM与合并为单次2倍宽度GEMM的性能优势，并图解chunk切分与SiLU逐元素相乘流程。

![MergedColumnParallelLinear 与 SwiGLU 融合](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_013_12m16s.webp)

### 4. Megatron 张量并行：每层仅两次 all_reduce（`13:28`，原第 32 页）

> 完整图解Attention与MLP的列并行+行并行切分及两次all_reduce同步点，并给出TP上限受限于KV头数的约束。

![Megatron 张量并行：每层仅两次 all_reduce](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_014_13m28s.webp)

### 5. 词表并行 Embedding 与 ParallelLMHead（`14:26`，原第 35 页）

> 对比VocabParallelEmbedding词表切分与all_reduce机制，以及ParallelLMHead在Prefill阶段仅投影最后1行的优化。

![词表并行 Embedding 与 ParallelLMHead](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_015_14m26s.webp)

### 6. Triton 写缓存核与 slot == -1 跳过机制（`14:34`，原第 36 页）

> 解析store_kvcache Triton核函数实现，并图解通过线性槽数组定位物理KV缓存及遇slot=-1跳过补齐token的逻辑。

![Triton 写缓存核与 slot == -1 跳过机制](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_016_14m34s.webp)

## 五、模型与核心算子

### 1. Triton 写缓存核 store_kvcache（`15:18`，原第 38 页）

> 解析 store_kvcache 的 Triton 核函数实现、线程级 KV 搬运及 slot=-1 补齐跳过以兼容 CUDA Graph 的机制。

![Triton 写缓存核 store_kvcache](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_017_15m18s.webp)

### 2. Attention.forward 双路径物理分流（`16:10`，原第 41 页）

> 展示 Attention.forward 基于 is_prefill 分流至 flash_attn_varlen_func 与 flash_attn_with_kvcache 两条执行路径。

![Attention.forward 双路径物理分流](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_018_16m10s.webp)

### 3. Qwen3 逐头 QK-Norm 与权重映射（`17:08`，原第 44 页）

> 剖析 qwen3.py 中先逐头 RMSNorm 再 RoPE 的实现、五合一权重映射表及图外计算 logits 的解耦设计。

![Qwen3 逐头 QK-Norm 与权重映射](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_019_17m08s.webp)

### 4. Sampler 四行融合与 Gumbel-max 变换（`18:00`，原第 47 页）

> 推导 Sampler 利用指数分布实现 Gumbel-max 采样的数学等价性，并说明不采用 multinomial 的编译融合优势。

![Sampler 四行融合与 Gumbel-max 变换](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_020_18m00s.webp)

## 六、KV与块管理

### 1. PagedAttention 分页与免 CoW 机制（`18:54`，原第 49 页）

> 对比连续预留碎片与 256 词按需分页，给出 Block 数据结构并解释推理场景无需写时复制（CoW）的原因。

![PagedAttention 分页与免 CoW 机制](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_021_18m54s.webp)

### 2. Sequence 三态流转与跨核瘦身（`19:46`，原第 50 页）

> 梳理 Sequence 的 WAITING/RUNNING/FINISHED 状态机、核心字段以及 __getstate__ 多卡 IPC 序列化瘦身策略。

![Sequence 三态流转与跨核瘦身](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_022_19m46s.webp)

### 3. 满块判定与 reversed 倒序回收（`20:48`，原第 51 页）

> 详解 BlockManager 的满块边界判定、free/used 块表维护及 deallocate 倒序回收保持链表局部性的逻辑。

![满块判定与 reversed 倒序回收](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_023_20m48s.webp)

### 4. xxh64 链式前缀哈希与满块登记（`21:38`，原第 54 页）

> 图解跨请求前缀共享的 xxh64 链式哈希计算规则，以及 hash_blocks 仅对满块登记哈希、半满末块留白的机制。

![xxh64 链式前缀哈希与满块登记](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_024_21m38s.webp)

### 5. 前缀匹配演练与末块防重叠（`22:54`，原第 58 页）

> 以 12-Token 实例演练活跃块命中、空闲旧块复用及末块不查表强制重算 logits 的分配流程。

![前缀匹配演练与末块防重叠](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_025_22m54s.webp)

## 七、调度与连续批处理

### 1. Scheduler 上下双轨纯批次调度（`23:38`，原第 60 页）

> 展示 schedule() 的纯 Prefill 上轨与纯 Decode 下轨分流架构，说明 vLLM V0 单步单一状态对 CUDA Graph 的适配。

![Scheduler 上下双轨纯批次调度](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_026_23m38s.webp)

### 2. Prefill 预算上限与三个循环出口（`24:24`，原第 63 页）

> 结合源码拆解 max_num_batched_tokens 与 max_num_seqs 预算约束、FCFS 队头阻塞及 Prefill 调度的三个退出条件。

![Prefill 预算上限与三个循环出口](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_027_24m24s.webp)

### 3. Chunked Prefill 与 vLLM V1 对比（`25:16`，原第 65 页）

> 演示大请求分块预填充流程，并对比 nano-vllm 拉长 ITL 的副作用与 vLLM V1 统一词数预算同批混跑方案。

![Chunked Prefill 与 vLLM V1 对比](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_028_25m16s.webp)

### 4. Decode 尾部抢占与防死循环控制（`26:18`，原第 68 页）

> 图解显存不足时牺牲队尾请求退回 waiting 的抢占机制，及 while...else 逻辑避免死循环与保持顺序的源码实现。

![Decode 尾部抢占与防死循环控制](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_029_26m18s.webp)

### 5. postprocess 四步收尾与边界处理（`27:06`，原第 70 页）

> 梳理 postprocess 满块登记、计数更新、半满 Prefill 拦截与终结回收四步流水线及 max_tokens==1 边界情况。

![postprocess 四步收尾与边界处理](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_030_27m06s.webp)

## 八、执行引擎与多卡

### 1. ModelRunner 启动与单步执行流水线（`27:50`，原第 72 页）

> 总览 model_runner.py 的 __init__ 六步严格启动时序与 run() 单步五阶段 GPU 执行闭环。

![ModelRunner 启动与单步执行流水线](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_031_27m50s.webp)

## 九、执行器与图优化

### 1. Prefill 阶段槽位映射手算（`28:48`，原第 74 页）

> 以 10-Token 实例逐格演示 block_id * 4 + offset 到物理 slot_mapping 的完整计算与锁页异步拷贝。

![Prefill 阶段槽位映射手算](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_032_28m48s.webp)

### 2. Decode 阶段两个 -1 的本质区别（`29:36`，原第 76 页）

> 对比 prepare_decode 中 block_tables 右侧补 -1（二维张量对齐）与 slot_mapping 填 -1（CUDA Graph 补齐序列跳过写入）的不同语义。

![Decode 阶段两个 -1 的本质区别](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_033_29m36s.webp)

### 3. 全局 Context 隐式状态设计（`30:10`，原第 77 页）

> 对比逐层透传的臃肿签名与 utils/context.py 全局单例旁路直达方案，阐明其依赖单线程串行执行的前提。

![全局 Context 隐式状态设计](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_034_30m10s.webp)

### 4. KV Cache 显存池公式与实算（`31:06`，原第 79 页）

> 给出显存预算划分示意图与 KV 块数 N_blk 计算公式，并以 Qwen3-0.6B 为例实算单块 28 MiB 的显存占用。

![KV Cache 显存池公式与实算](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_035_31m06s.webp)

### 5. CUDA Graph 36档倒序录图（`31:56`，原第 82 页）

> 解析 capture_cudagraph 仅针对 Decode 阶段从 512 到 1 倒序录图以共享 graph_pool 显存池的核心实现，并标明采样在图外执行。

![CUDA Graph 36档倒序录图](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_036_31m56s.webp)

### 6. 多卡共享内存 RPC 与 NCCL 协同（`34:08`，原第 87 页）

> 展示控制面 1 MiB SharedMemory+Event 微缩 RPC 与数据面 NCCL 张量汇合架构，并提示端口与共享内存名硬编码的冲突隐患。

![多卡共享内存 RPC 与 NCCL 协同](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_037_34m08s.webp)

### 7. bench.py 性能基准与边界拆解（`35:04`，原第 88 页）

> 客观对比 nano-vllm 与 vLLM（1434 vs 1362 tok/s）的评测口径，总结约 1200 行代码复刻四大机制的工程适用边界。

![bench.py 性能基准与边界拆解](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_038_35m04s.webp)

## 十、全章总结

### 1. 一次 step() 源码全景调用链（`35:14`，原第 90 页）

> 以全景架构图串联 LLMEngine.step() 到 Scheduler、BlockManager、ModelRunner、Qwen3Layer 与 Sampler 的完整执行链路。

![一次 step() 源码全景调用链](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_039_35m14s.webp)

### 2. 核心原理与1200行源码落点对照（`36:20`，原第 93 页）

> 系统对照 PagedAttention、Continuous Batching、Prefix Cache、Chunked Prefill 及算子图优化在 nano-vllm 中的具体源码落点。

![核心原理与1200行源码落点对照](https://raw.githubusercontent.com/whaili/vid2slides-notes/main/notes/7708201233286286627/slides/slide_040_36m20s.webp)

---

[← 返回总目录](../../README.md)
