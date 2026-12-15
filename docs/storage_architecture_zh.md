# 架构与 API 契约

[English](storage_architecture.md) | [增量检查点与流式 Compaction](incremental_checkpoint_zh.md) | [Lance 存储与 Gravitino 集成指南](lance_storage_and_gravitino_zh.md) | [性能与可靠性报告](performance_and_reliability_report_zh.md) | [动态学习率](dynamic_learning_rate_zh.md)

本文档面向系统工程师与架构师，系统性阐述 Sparse Embedding 存储引擎的总体架构、并发与内存模型、分层存储拓扑、淘汰调度以及分布式接口契约。

---

## 1. 系统概述与设计哲学

Sparse Embedding 存储引擎专为现代深度推荐系统、搜索排序与大模型稀疏检索场景设计，用于高效托管高达数亿乃至数十亿容量的高维稀疏参数表。

针对推荐场景中高并发离散访存、参数倾斜严重以及超大显存/内存容量诉求，引擎秉承以下核心设计哲学：

- **读路径完全无锁 (Lock-Free Hot Paths)**：前向查询（Forward / Lookup）完全绕过全局锁与分片互斥锁，定位槽采用乐观 SeqLock 读取，实现零加锁、零原子计数写开销。
- **单周期分支消除寻址 (Branchless Addressing)**：物理页表采用平坦紧凑的指针目录，寻址通过位移与掩码位运算单步完成，消除虚函数与多级指针跳转开销。
- **软硬件协同自适应 (Hardware Auto-Tuning)**：自动探测系统物理内存与 NUMA 拓扑，启动时自适应微基准校准最优物理页大小。
- **分层存储与透明溢写 (Tiered Storage & Spill)**：支持纯内存模式（MemoryOnly）与自适应磁盘溢写（AutoStorage），内存超额时通过虚拟内存重映射（`MAP_FIXED`）实现匿名页到文件后备页的平滑换出。
- **防御式设计与 Fail-Fast 契约**：拒绝任何可能导致数据损坏或静默不一致的隐式回退；参数非法、容量耗尽或系统异常时严格抛出异常。

---

## 2. 总体分层架构

Sparse Embedding 存储引擎自顶向下分为五层：

```text
┌─────────────────────────────────────────────────────────────┐
│                       Python API 层                         │
│       EmbeddingStore / EmbeddingConfig / Partitioner        │
└──────────────────────────────┬──────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────┐
│                    并发哈希路由与定位层                     │
│  MapBundle ──► FlatKeyDirectory ──► SegmentedLocator         │
└──────────────────────────────┬──────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────┐
│                    物理分页存储管理层                       │
│  StablePageDirectory ──► StoragePage (RAM / Spill SSD)      │
└──────────────────────────────┬──────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────┐
│                    缓存淘汰与自适应局部性                   │
│  Eviction Thread ──► Boltzmann Policy ──► Coaccess Sketch   │
└──────────────────────────────┬──────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────┐
│                    分布式分片与持久化层                     │
│  PartitionerRegistry (SIMD)  │  Dual-Lance 2PC Checkpoint   │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. 并发模型与无锁查询

### 3.1 哈希路由与分片发布

查询的核心解析路径为：`Key Hash -> Shard ID -> slot_id -> SegmentedLocatorTable -> arena_index`。

- **只读查询 (Lookup)**：在 Epoch 保护下读取分片键目录和 32 位槽位 ID，再通过 locator 定位物理行。使用线程本地缓存的读路径在验证命中后可跳过目录探测。
- **在线插入 (Insert)**：`lookup_or_insert` 对已存在 Key 走 Epoch 保护的软件预取无锁快路径；缺失 Key 在分片锁外完成 Arena 分配与载荷初始化，随后通过避免锁护航的 `try_lock` 优先分片调度在分片写互斥锁内复查并逐 key 原位发布槽位 ID。同批次 Key 允许先后可见。Checkpoint 捕获会等待活跃写操作结束。
- **目录替换 (Directory Replacement)**：扩容改变桶布局、删除或槽位轮转时原子发布新目录，已退役目录通过 Epoch 安全回收。

### 3.2 定位槽与纯乐观 SeqLock

定位槽管理由 `SegmentedLocatorTable` 负责，由 32 KiB 的固定段组成，每个槽位包含 8 字节对齐的 `{sequence, arena_index}`：

- **读取与原地更新**：只读 lookup 使用乐观读取并校验槽位序号。更新已有行的 `assign` 和需要更新分数的 lookup 持有 locator 读保护，使所在行在更新期间保持原位。优化器在 locator 批次写保护范围内更新参数。
- **搬迁感知与 ABA 防护**：当后台 Compaction 迁移物理页修改 `arena_index` 时，通过 CAS 将 sequence 置为奇数，完成数据拷贝后再原子发布新的偶数 sequence 与新地址。并发 Reader 检测到版本变动会自动重试。当 sequence 接近回绕时，目录会自动将该键轮转至新槽位并退休旧槽位。

### 3.3 两级平坦物理页目录 (`StablePageDirectory`)

数据页使用分段地址目录。启用分数策略时，arena 另行分配分数页、页句柄和分数地址目录。页号和页内偏移由 arena 索引计算。

$$\text{page\_id} = \text{index} \gg \text{entries\_shift}, \quad \text{slot\_offset} = \text{index} \ \& \ \text{slot\_mask}$$

每个已分配槽位保存一个 64 位键、一个 64 位 owner 序号和一个独立的原子存活标记。在本报告的 x86-64 平台上，这三项合计每槽 17 字节。扫描线程在 epoch 保护下读取已发布的 owner 页指针。空页退役时，arena 撤下该指针，待已有读线程退出当前 Epoch 后释放该页资源。槽位的 owner 序号达到最大偶数后，分配器在复用时跳过该槽位。

### 3.4 四级软件流水线预取

稀疏嵌入检索与训练更新属于跳跃式非连续访存，硬件 Stream Prefetcher 无法有效预测。引擎在前向与反向热路径中构建了四级软件流水线预取体系：

1. **第 1 级（输入特征预取）**：预取未来样本的 `keys[i + dist]`、`row_lengths` 与 `offsets`。
2. **第 2 级（输出缓冲区预取）**：对目标输出内存 `out_flat_values + offset` 发出写意图预取。
3. **第 3 级（哈希目录桶预取）**：计算未来 key 的哈希并提前将目录桶缓存行载入 L1/L2 缓存。
4. **第 4 级（定位槽与优化器状态预取）**：预取 8 字节对齐的 `LocatorSlot` 及优化器一阶动量（$m$）、二阶动量（$v$）状态行，有效掩盖 LLC Cache Miss 带来的内存停顿。

### 3.5 优化器状态分层内存对齐布局 (`OptimizerRowLayout`)

在现代稀疏优化器（如 Adam）中，优化器状态包含多维浮点动量向量与标量迭代步数计数器。为了彻底消除内存膨胀同时不影响 SIMD 向量化计算，`OptimizerStateArena` 提供了细粒度的行布局对齐策略：

- **`OptimizerRowLayout::kCacheLineAligned` (64 字节对齐跨度)**：
  - 应用于一阶动量（$m$）与二阶动量（$v$）；
  - 行跨度向上对齐至 64 字节 (`std::max(sizeof(ParamT) * dim, 64UL)`)，保证 512 位 AVX-512 FMA 向量加载与写回指令执行时绝不发生跨缓存行切分惩罚。
- **`OptimizerRowLayout::kNaturalAligned` (4 字节紧凑自然对齐)**：
  - 应用于 Adam 步数计数器（`step_state`），其每行仅为一个标量 `uint32_t`（4 字节）；
  - 页起始地址保持 64 字节对齐，而页内槽位行跨度严格紧凑为 4 字节 (`sizeof(uint32_t)`)；
  - **物理页规格**：默认 4,096 槽物理页分配规格仅为 **16 KiB**（$4096 \times 4\text{ B}$）；
  - **缓存局部性**：单条 64 字节缓存行可容纳 16 个槽位的 step 计数器，262,144 个预留槽位的计数器占 1 MiB。

---

## 4. 存储分层与自适应硬件调优

### 4.1 硬件资源感知与自适应调优

存储引擎在底层独立维护硬件自适应组件：

- **硬件资源探测 (`SystemResourceProbe`)**：直接从 `/proc/meminfo` 解析高精度的 `MemAvailable`，并通过 `libnuma` 探测 NUMA 节点与物理核心分布。
- **启动自适应校准 (`StorageResourceTuner`)**：在引擎启动时针对 `{4096, 8192, 16384}` 候选页大小执行短微基准测试（结合维度、Worker 数与工作负载类型），选取中位耗时最优的页大小。若显式配置了 `entries_per_page` 则跳过校准。
- **动态最大页数 (`max_pages`)**：根据可用物理内存的 75% 预算自动推导最大页数，并严格对齐至 NUMA 节点倍数。

### 4.2 内存模式与磁盘溢写 (Spill-to-Disk)

- **`MemoryOnly`**：纯内存模式，禁用磁盘溢写。当分配超出内存预算时直接抛出异常。
- **`AutoStorage`**：自适应溢写模式。后台线程监控驻留内存的水位线（High Watermark 与 Low Watermark）：
  - 当内存达到高水位时，后台淘汰线程唤醒，将冷页面写入 Spill 目录；
  - 利用 Linux `mmap(MAP_FIXED)` 系统调用，将虚拟内存地址从匿名物理内存透明重映射到磁盘文件后备页，上层无感；
  - 内存回落至低水位后，后台换页线程自动休眠。

---

## 5. 缓存淘汰与自适应局部性机制

### 5.1 分数阈值淘汰 (`evict_by_score`)

- 淘汰接口通过每 Worker 有界堆收集分数不高于 `max_score` 的存活 Entry，临时内存开销仅与淘汰预算成正比，而非与整表大小线性增长。
- 最终删除在目标 Shard 的 Writer Mutex 下重新校验目录项、定位槽与存活标记，无需全表全局独占锁。

### 5.2 Boltzmann 效用模型与共访局部性感知

为提高缓存命中率，引擎实现了自适应页面效用评价系统：

- **自适应 Boltzmann 策略 (`AdaptiveBoltzmannPolicy`)**：
  $$\text{weight}_i = \frac{\exp(-(\text{utility}_i - \min(\text{utility})) / T)}{\sum_j \exp(-(\text{utility}_j - \min(\text{utility})) / T)}$$
  页面效用结合了热度衰减、共访密度（Co-access Density）与驻留时长。效用越高的页面被淘汰的概率越低。
- **共访草图 (`CoaccessSketch`)**：前向查询异步无阻塞采样共现特征键，后台轻量更新页间共访计数。高频共访的特征通过整页搬迁（Compaction）聚集在相邻的连续内存页中，显著提升 CPU 缓存局部性。

---

## 6. 生命周期管理与 Epoch 反压机制

所有可能被活跃并发 Reader 访问的对象（包括可替换的 `MapBundle`、`StoreSnapshot`、定位槽与物理页）均统一托管在基于 Epoch 的 `RetirementPressure` 域中：

- **三级反压控制**：
  1. **Normal 阶段**（低于 `backpressure_fraction = 0.15`）：系统全速吞吐。
  2. **Backpressure 阶段**（介于 0.15 与 0.25 之间）：写操作与 Compaction 执行有限 CPU pause，放缓写入。
  3. **Circuit 阶段**（达到 `circuit_fraction = 0.25`）：触发熔断保护，拒绝生成新退休对象的控制面修改并直接抛出异常，防止内存暴涨。
- **安全资源回收**：当确认没有并发 Reader 引用时，已退役物理页与元数据方被释放，`retired_bytes` 计数清零。

---

## 7. 分布式分片体系 (Partitioner Registry)

### 7.1 分片器注册中心 (`PartitionerRegistry`)

C++ 核心层通过统一 Facade 管理分片算法工厂：
- `sparse_embedding.modulo`：规范化整数取模（支持负数安全映射）。
- `sparse_embedding.hash`：MurmurHash3 雪崩哈希，支持指定 seed。
- `sparse_embedding.fast_range`：Lemire FastRange 无除法快速范围分片。
- 支持通过 `register_factory` 动态注入自定义分片算法。

### 7.2 向量化切片过滤 (`filter_span`)

在连续 Arrow 键切片上调用 AVX-512 `filter_span` 内核，批量生成字节掩码并提取匹配行索引，供离线恢复或通信调度器高速向量化过滤。

### 7.3 Python 弹性分片策略 (`PartitionStrategy`)

Python 端分片策略与物理集群拓扑完全解耦：

```python
import numpy as np
import sparse_embedding as se

keys = np.array([10, 20, 30, 40], dtype=np.uint64)

# 1. 声明式分片策略 (拓扑晚绑定)
strategy = se.HashPartition(seed=42)

# 2. 传入目标卡数直接计算目标分片
ranks = strategy(keys, partition_count=4)

# 3. 向量化过滤指定分片下的键
filtered_keys = strategy.filter(keys, target_shard=0, partition_count=4)

# 4. 函数式便捷接口
ranks_func = se.partition(keys, partition_count=4, algorithm="sparse_embedding.hash")
```

---

## 8. Checkpoint 子系统接口契约

存储引擎与持久化 Checkpoint 子系统深度协同，遵循以下契约：

- **二元组唯一标识**：Embedding 与优化器状态使用 `(dimension, key)` 二元组作为全局唯一标识，支持不同维度表包含相同 key。
- **训练与推理状态隔离**：
  - 训练实例：分配并管理优化器状态页（Adam 一阶/二阶动量）；
  - 推理实例：配置 `EmbeddingConfig(enable_optimizer=False)` 构建权重专属 Store，杜绝分配优化器状态内存。
- **目标分区恢复**：`RestorePlan.from_partition` 直接描述当前分区。同一种计划类型同时覆盖相同与变化后的目标拓扑；规范 entries 的路由仍由 native 分片器负责，page-image 加载只通过 `IngestionEngine.FAST_PAGE_CACHE` 选择。
- **两阶段提交与 Lance 湖仓持久化**：底层通过 `snapshot_manifest.lance`（控制面元数据账本）与 `entries.lance`（数据面物理切片）实现 2PC 原子发布与恢复。
- **增量检查点与变动日志 (Mutation Journal)**：
  - `enable_mutation_journal = True`（默认）：分片变动日志追踪脏数据与删除墓碑，支持无阻塞一致性切片与多版本流式 Compaction。
  - `enable_mutation_journal = False`：关闭变动追踪与热路径原子序号预留，免除记录结构内存开销；关闭时请求增量保存将抛出 `RuntimeError`，全量快照与恢复功能不受影响。

> 完整的 Lance 检查点存储架构、两阶段提交、增量恢复与 Gravitino 集成规范，请参阅专门文档：[Lance 存储与 Gravitino 集成指南](lance_storage_and_gravitino_zh.md) 及 [增量检查点与流式 Compaction](incremental_checkpoint_zh.md)。

---

## 9. Python 配置指南

```python
import sparse_embedding as se

# 1. 配置分层存储策略 (AutoStorage 支持内存超额自动溢写至 SSD)
storage = se.AutoStorage(
    memory_limit_bytes=4 << 30,          # 驻留内存上限 4 GiB
    spill_directory="/mnt/nvme/spill",    # 磁盘溢写目录
    max_spill_bytes=100 << 30,           # 磁盘最大容量 100 GiB
    high_watermark=0.8,                  # 达到 80% 触发后台换出
    low_watermark=0.6,                   # 降至 60% 换出休眠
)

# 2. 配置 EmbeddingStore 参数
config = se.EmbeddingConfig(
    dims=[128],                          # Embedding 向量维度
    thread_budget=8,                     # 内部工作线程数
    storage=storage,                     # 存储后端
    key_dtype="uint64",                  # 键数据类型 (支持 int32/uint32/int64/uint64)
    value_dtype="float32",               # 物理值类型
    optimizer_dtype="float32",           # 优化器动量类型 (支持 bf16/fp16/fp32)
    gradient_dtype="bfloat16",           # 缩放后梯度累积类型 (可选)
    gradient_scale=1.0,                  # 存储前将输入梯度除以该系数
    enable_optimizer=True,               # 设为 False 用于纯权重推理 Store
    enable_mutation_journal=True,        # 设为 False 可关闭 CDC 变动追踪以降低内存驻留与热路径记账
    storage_tuning=se.StorageTuningOptions(
        target_capacity_keys=10_000_000, # 预估键容量
        memory_budget_bytes=4 << 30,     # 内存调优预算
        entries_per_page=4096,           # 物理页大小 (4096/8192/16384)
    ),
)

# 3. 创建 Store 实例
store = se.EmbeddingStore(config, score_policy="lfu")
```

`gradient_dtype` 独立控制 transient 累积 arena，与 `value_dtype` 无关。
`optimizer_step(normalization_steps=n)` 将存储的累积和乘以
`gradient_scale / n`，再把归一化后的 FP32 梯度交给优化器；`optimizer_dtype`
只控制优化器状态。比如 FP16 embedding 表可以使用 FP32 梯度累积和 FP32 Adam 状态。

---

## 10. 遥测指标与运维排障

周期采样使用 `store.storage_snapshot()`，通过无锁原子读独立返回 `memory_bytes`、`evictable_memory_bytes`、`spill_bytes`、`memory_limit_bytes`、`spill_count` 和 `swap_out_count`，不取存储锁也不消费告警；文件映射量不等于物理磁盘 I/O。首次发生 spill 时，store 的 `TelemetryRing` 消费线程仅在 `stderr` 为 FIFO 或 socket 时执行一次非阻塞 best-effort 的 `SparseEmbeddingSpillWarning` 通知（在管道或 socket 读端关闭时不会触发 `SIGPIPE` 终止进程），对普通文件和设备则直接跳过且不计入丢弃计数。显式调用 `store.storage_stats()` 获取下表详细诊断并在首次 spill 后触发一次独立的 Python `RuntimeWarning`：

| 指标名称 | 类型 | 含义说明与运维指导 |
|---|---|---|
| `memory_bytes` | 字节 | 当前计入存储的驻留物理内存用量 |
| `evictable_memory_bytes` | 字节 | 标记为可淘汰的驻留物理内存用量（后台置换到磁盘的候选内存） |
| `spill_bytes` | 字节 | 当前存活的文件后备磁盘用量 |
| `memory_limit_bytes` | 字节 | 生效的驻留物理内存上限 |
| `spill_limit_bytes` | 字节 | 生效的磁盘 Spill 容量上限 |
| `spill_count` | 计数 | 磁盘后备页分配次数（含复用 Extent） |
| `swap_out_count` | 计数 | 后台匿名页向文件重映射的换出次数 |
| `eviction_selection_count` | 计数 | 后台淘汰线程已完成的选择轮数 |
| `eviction_evaluated_pages` | 计数 | 所有轮次累计评估打分的页面数 |
| `eviction_selection_ns` | 纳秒 | 累计淘汰选择所耗费的纳秒数 |
| `eviction_candidate_invalidated_count` | 计数 | 最终校验阶段失效的候选数（正常并发变动） |
| `retired_bytes` | 字节 | 已进入 Epoch 退休但尚未回收的字节数 |
| `retirement_pressure_state` | 状态 | 当前 Epoch 压力状态：`normal`、`backpressure` 或 `circuit` |
| `retirement_backpressure_count` | 计数 | 因 Epoch 压力主动执行 CPU pause 的写操作数 |
| `oldest_unreclaimed_age_ns` | 纳秒 | 最早未回收退休记录的存活年龄 |
| `epoch_stall_count` | 计数 | 发生严重延迟并记录 CRITICAL 日志的 Epoch 停顿次数 |
| `spill_directory` | 字符串 | 当前生效的磁盘 Spill 文件目录路径 |
