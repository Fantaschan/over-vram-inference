# Over-VRAM · 单卡长上下文推理

**M.M.O.Fantaschan（范立鹏）**　·　Paper II　·　2026-12-28

[中文论文 PDF](output/pdf/Over-VRAM-Single-GPU-Inference.pdf) · [Markdown 全文](output/pdf/Over-VRAM-Single-GPU-Inference.md) · [六份统计表](tables/) · [English summary](#english-summary) · [前作](https://github.com/Fantaschan/layerwise-prefill-kv-offload-public)

**一张 16 GB 显卡能否处理单独就占 16.875 GiB 的 KV 缓存，并在主存也受限时生成下一个 token？** 本实验让 Phi-3.5-mini-instruct 的模型权重常驻 RTX 5070 Ti，将 46,080 token 产生的完整历史保存在 SSD。进程组主存上限为 16 GiB，禁止交换。两种解码方法都连续完成了 8 步。实验机约有 62 GiB 物理内存，16 GiB 是 Linux 进程组配额。

![权重加提示词 KV 的容量下界](output/pdf/figures/over-vram-01.png)

## 从两张卡到一张卡

前作让预填充卡在层末卸载 KV，解码卡接管全部历史。本研究进一步测试如何在同一张卡上构造和反复读取这份历史。两种预填充顺序都接受了实测。解码从 P1 生成的缓存开始。P2 直接交接给 D1 或 D2 仍待联跑。

| 方法 | 在哪一步释放显存 | 已观察到的主要代价或收益 |
|---|---|---|
| P1 层优先 | 本层全部查询完成后 | 预填充无历史回读 |
| P2 分段回读 | 每段依次处理所有层 | 两段少占部分隐藏状态，需多读半份 KV |
| D1 逐层解码 | 每步按层复用工作区 | 原长纯 SSD 平均 3.3523 秒/步 |
| D2 同层分半 | 第一段归约后复用同一工作区 | 峰值少 542.8 MiB，仍需读取全部历史 |

![单步时间构成](output/pdf/figures/over-vram-04.png)

同样保留前 8 层历史在显卡，另 24 层由主存供给时，速度约为 SSD 的 2.41 倍。短输入 33,792 token 的 12.375 GiB 历史可完全放入主存，速度约为全部 SSD 的 2.48 倍。

**结果边界**　160 步贪心选择均与参考一致。相对原生 SDPA，37.31% 的词表分数超过诊断容差。按每种输入与方法各取一份为 39.75%。固定算法时，切换介质后完整分数和新增 KV 摘要一致。这些数据不能证明任意长输出或采样时质量无损。

## English summary

This follow-up to our dual-GPU work asks whether the decode device must retain the full prompt cache. With one 16 GB GPU and a swap-disabled 16 GiB host process-group budget, both layer-at-a-time decode and split attention completed eight autoregressive steps from a 16.875 GiB prompt cache. Splitting reduced peak GPU allocation by 542.8 MiB while reading the same number of bytes. At equal GPU residency, serving the remaining history from RAM was about 2.41 times as fast as reading it from SSD.

Both prefill schedules were tested. End-to-end generation used layer-major prefill only. All 160 greedy decisions matched the native reference, while 37.31% of logit entries exceeded the elementwise tolerance across repeated runs. Matching greedy output on these two prompts does not establish general generation equivalence.

## 离线核算

运行以下命令只需 Python 3.9 或更高版本的标准库。

```bash
python -B public_check.py tables
```

[核算工具](public_check.py)可复算回读量、耗时、主存峰值、速度比和数值误差的统计关系。程序不下载模型，也不代替独立实机复验。

| 数据 | 口径 |
|---|---|
| [预填充基线](tables/prefill_baselines.csv) | 原生与分块对照、失败位置 |
| [SSD 预填充](tables/prefill_ssd.csv) | 两个模型，释放策略、分段及摘要计算时机 |
| [受限主存预填充](tables/prefill_host.csv) | SSD、按需主存、预分配和混合存储 |
| [解码时间与流量](tables/decode_performance.csv) | 逐组时间、读取量、显存分配峰值与配对进程主存峰值 |
| [完整分数](tables/decode_numerics.csv) | 逐元素容差与贪心匹配 |
| [局部归并与控制](tables/decode_controls.csv) | 512 个层步组合与同算法参考 |

## 引用

M.M.O.Fantaschan（范立鹏）. 显存与主存双重约束下的超显存限制单卡大语言模型推理：分层预填充、流式解码与多级 KV 缓存卸载. 技术报告，2026 年 12 月 28 日。

## 公开材料范围

本版本提供论文、插图、汇总表和独立核算脚本。数据按输入长度和方法分组，保留显卡型号、软件配置和计量单位。未分发原始运行日志、模型输出向量、设备标识、主机环境信息、模型权重或完整 KV。
