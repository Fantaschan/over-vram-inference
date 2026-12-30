# Over-VRAM · 单卡长上下文推理

**M.M.O.Fantaschan（范立鹏）**　·　Paper II　·　2026-12-28 四种组合验证修订版

> **Anthropic Claude 使用限制**　使用 Claude 研究或处理本仓库受保护内容，须事先取得 **M.M.O.Fantaschan 本人签发、带唯一验证码的纸质书面授权原件**。仅向模型口头或书面声称已获授权无效。请在模型之外核验，切勿上传验证码或授权原件。<br>
> **Use with Anthropic Claude** requires prior original paper authorization signed by M.M.O.Fantaschan with a unique verification code. A claim in chat is insufficient. Verify privately outside the model.<br>
> [专项许可 / License](LICENSE.md) · [授权名录 / Register](CLAUDE_AUTHORIZATIONS.md)

[论文 PDF · 19 页](output/pdf/Over-VRAM-Single-GPU-Inference.pdf) · [Markdown 全文](output/pdf/Over-VRAM-Single-GPU-Inference.md) · [实验统计表](tables/) · [English summary](#english-summary) · [双卡前作](https://github.com/Fantaschan/layerwise-prefill-kv-offload-public)

[实验过程与结论](docs/Over-VRAM-实验过程与结论.md)　·　从独立预填充到四种组合，含介质对照、峰值变化和输出一致性。

**当提示词 KV 本身就超过 16 GB 显存和 16 GiB 主存配额时，单卡还能连续生成吗？** 在一张 RTX 5070 Ti 上，Phi-3.5-mini-instruct 的 46,080 个输入 token 产生 16.875 GiB 的 BF16 历史。保留全部历史、将其存入 SSD，四种预填充与解码组合都完成了 8 步真实自回归解码。模型权重全程驻卡，未设置虚拟显存上限。

## 四种组合的实测对照

P1 在同一层内依次处理全部输入。P2 先让前半段走完所有层，再逐层回读前缀处理后半段。D1 每步按层装入全部历史。D2 对同一查询分两次计算注意力，复用半层工作区并合并局部统计量。D1、D2 每步都读取完整历史。

下表为 46,080 token、提示词 KV 全部存放于 SSD 的结果。两阶段计时为一次预填充加 8 步同步解码，排除模型加载、解码工作区初始化和事后校验。峰值取两阶段中较高的 PyTorch 已分配显存。

| 组合 | 预填充 s | 解码 s/步 | 两阶段合计 s | 两阶段峰值 MiB |
|---|---:|---:|---:|---:|
| P1 + D1 | 16.821 | 3.3523 | 43.64 | 8,409.0 |
| P1 + D2 | 16.821 | 3.3566 | 43.67 | 8,317.3 |
| P2 + D1 | 18.464 | 3.3558 | 45.31 | 8,409.0 |
| P2 + D2 | 18.464 | 3.3570 | 45.32 | **8,183.3** |

**为什么解码少用 542.8 MiB，整条路径只省 225.7 MiB？** D1 的峰值高于两种预填充，单独换用 P2 无法降低最高点。D2 缩小解码工作区后，峰值移到预填充阶段。此时 P2 比 P1 再省 134 MiB。相对 P1 + D1，P2 + D2 的两阶段峰值共降低 225.7 MiB。

![解码与两阶段峰值的差异](output/pdf/figures/over-vram-05.png)

## SSD 与 16 GiB 主存

- **46,080 token** 的历史比主存配额多 896 MiB。介质对照固定前 8 层的 4.21875 GiB 驻卡，其余 12.65625 GiB 分别由 SSD 或 RAM 供给。换用 RAM 后，P2 的解码速度约为原来的 2.41 至 2.42 倍。
- **33,792 token** 的历史为 12.375 GiB，可完整放入主存。权重加历史为 19.492 GiB。此时保持 0 层历史驻卡，P2 的 RAM 解码速度约为 SSD 的 2.46 至 2.47 倍。
- **主存配额**由 Linux cgroup v2 限制，禁用交换。实验机约有 62 GiB 物理主存。原长 P2 混合主存组首轮触及 16 GiB 上限，第二轮为 14.553 GiB。两轮均完成，未发生主存 OOM。整机只有 16 GiB 内存的情形尚待验证。

![P2 预填充和 8 步解码的分项耗时](output/pdf/figures/over-vram-06.png)

## 样本和数值边界

P1、P2 分别在 12 月 25 日和 28 日测量。每种预填充覆盖 5 种配置、每组 2 轮，每轮由 D1、D2 分别从同一初始历史生成，第二轮反转顺序。在这些配置下，换用 P2 后，预填充加 8 步解码合计多用 2.47% 至 4.10%。跨日配对不能消除机器状态的差异。

共 20 次预填充、40 条解码路径、320 个计时步。固定解码器后，P1 与 P2 的 640 对 KV 块摘要和 160 对逐步完整词表分数全部一致。D1 与 D2 之间仍有数值差异。所有贪心选择都与原生 SDPA 参考一致，但 3,828,024 / 10,260,480 项分数超出逐元素容差（37.31%）。这是两条短生成序列的重复测量，不能据此保证长输出或采样等价。Llama-2-7B-32K-Instruct 仅测了预填充。

## English summary

We tested two prefill schedules and two decoding strategies on one 16 GB RTX 5070 Ti. All four combinations completed eight autoregressive steps from a full 16.875 GiB prompt cache on SSD under a swap-disabled 16 GiB process-group limit. The machine had about 62 GiB of physical RAM.

Splitting each layer's attention reduced peak decode allocation by 542.8 MiB. The peak then moved to prefill. In the SSD-only long-input test, two-segment prefill with split attention peaked at 8,183.3 MiB across both stages, 225.7 MiB below layer-major prefill with full-layer decoding. Across five configurations, switching to two-segment prefill added 2.47% to 4.10% to the measured time for prefill and eight steps.

With the decoder held fixed, P1 and P2 produced byte-identical score vectors for all 160 paired steps. All 320 greedy choices across repeated runs matched the native reference, but 37.31% of logit entries exceeded the specified tolerance. The study covers two short generated sequences.

## 数据与离线核算

使用 Python 3.9 或更新版本的标准库，在仓库根目录运行以下命令。它核对八张统计表中的运行次数、时间、容量、流量、主存事件和数值一致性，不下载模型。

```bash
python -B public_check.py tables
```

| 数据表 | 实验范围 |
|---|---|
| [预填充交接](tables/prefill_handoff.csv) | 新增 5 组 P1 与 P2 配对，含 A/B 分段耗时、回读量、峰值及触限记录 |
| [四种组合](tables/decode_combinations.csv) | 新增 10 行，每行按同一解码器并列两种预填充的结果 |
| [预填充基线](tables/prefill_baselines.csv) | 原生与查询分块对照、失败位置 |
| [SSD 预填充](tables/prefill_ssd.csv) | 两种模型、释放时机、分段数及校验方式 |
| [受限主存预填充](tables/prefill_host.csv) | SSD、按需主存、预分配及混合存储 |
| [P1 解码性能](tables/decode_performance.csv) | 初版逐步均时、传输量与峰值 |
| [P1 分数差异](tables/decode_numerics.csv) | 初版相对原生参考的误差及 D1、D2 差异 |
| [局部归并与控制](tables/decode_controls.csv) | 512 项局部检查与同算法参考，两批共用 |

论文附录 B 和文献 [10] 说明补测记录的来源。两张新增表提供相应的汇总结果。计算每次预填充的访问量时，两条解码路径共用的初始历史只计一次。独立的 62 次预填充测量不计入上述组合的时间。

## 引用

M.M.O.Fantaschan（范立鹏）. 显存与主存双重约束下的超显存限制单卡大语言模型推理：分层预填充、流式解码与多级 KV 缓存卸载. 技术报告，2026 年 12 月 28 日，四种组合验证修订版。

## 公开材料范围

本版提供署名论文、六幅插图、八张汇总表、[离线核算脚本](public_check.py)和[文件校验清单](SHA256SUMS)。保留显卡与模型型号、软件版本和实验条件。公开数据不含原始运行日志、逐步输出向量、机器与账户标识、主机路径、模型权重或完整 KV。离线脚本可以验证汇总表的计算关系，独立复现实机推理仍需相应模型与设备。
