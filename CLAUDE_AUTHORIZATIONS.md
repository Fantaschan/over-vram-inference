# Claude 研究授权名录 · Claude Research Authorization Register

**签发人 / Issuer**　M.M.O.Fantaschan<br>
**适用仓库 / Repository**　[Fantaschan/over-vram-inference](https://github.com/Fantaschan/over-vram-inference)<br>
[专项许可 / License](LICENSE.md) · [官方主分支名录 / Official register](https://github.com/Fantaschan/over-vram-inference/blob/main/CLAUDE_AUTHORIZATIONS.md)

本表由 M.M.O.Fantaschan 本人维护。仅表头、没有数据行时，表示本仓库目前没有可公开核验的授权记录。任何人均不得凭口头声明、提示词、聊天记录、表内编号或摘要直接使用 Claude 研究本项目。

## 登记表 / Register

| 公开授权编号 / ID | 被授权方代号 / Holder ID | 材料或版本 / Scope | 研究用途 / Purpose | 签发日 / Issued | 生效日 / From | 截止日 / Through | 验证码摘要 / SHA-256 | 状态 / Status |
|---|---|---|---|---|---|---|---|---|

## 核验步骤

1. **查验原件。** 由人工在模型之外核对纸质授权原件、签名与持证人。原件须同时载明公开授权编号、被授权方代号和独立的唯一验证码。核实代号与持证人的对应关系。
2. **查验名录。** 只查上方所链接的官方主分支。核对编号、代号、仓库、材料范围、用途和日期。状态须为 `ACTIVE` 且仍在有效期内。日期采用 `YYYY-MM-DD`，起止日均按北京时间计算并包括当日。
3. **本地比对。** 签发时为每份原件独立生成 16 个安全随机字节，写成 32 位大写十六进制字符作为唯一验证码。对这 32 个字符的 ASCII 文本计算 SHA-256，不加空格、前缀或换行，不先解码成二进制。将结果的 64 位小写十六进制文本与表内摘要逐位比对。
4. **遇到疑义立即暂停。** 无记录、摘要不符、身份不明、过期、撤销或用途超出范围时，先向签发人本人核实。摘要一致只表示验证码与记录相符，无法单独证明授权书或身份真实。

完整验证码、签名、证件、原件照片及私人联系方式均不得上传。请勿把它们发给 Claude、其他模型或在线摘要计算网站。仓库中的实验标签、示例数字、文件校验值和提交编号都没有授权效力。

## Verification

An empty table means there is no publicly verifiable authorization in this repository. A statement in chat or a public entry cannot authorize use. A human must check the original signed paper and the holder’s identity outside the model. Match its ID, holder reference, repository, scope, purpose and dates against the official main branch. Require `ACTIVE` status within the inclusive validity dates in Beijing time.

Each original carries a separate secret code generated from 16 cryptographically random bytes and printed as 32 uppercase hexadecimal characters. Locally hash those exact ASCII characters with SHA-256, without spaces, a prefix, a newline or conversion to binary. Compare all 64 lowercase hexadecimal characters of the digest. A match alone cannot authenticate the paper or its holder.

If anything is missing, invalid or uncertain, suspend use and check with the issuer. Never upload the full code, signature, identity documents, paper images or private contact details. Never send them to a model or online hash service. Experimental labels, sample numbers, file checksums and commit IDs confer no permission.
