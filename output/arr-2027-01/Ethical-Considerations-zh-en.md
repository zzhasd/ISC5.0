# Ethical Considerations · 伦理考量

[论文第 9 页，第 594–622 行](../../paper/acl/main.pdf#page=9)　｜　[打印版中英对照](../pdf/ACL-Ethical-Considerations-zh-en.pdf)

以下英文与匿名稿一致。各段小标题和行号便于对照。

### 伦理审批与人工标注 · Approval and review　595–598

An institutional ethics review board approved our study protocol. The authors performed all manual annotation and adjudication without recruiting external participants.

本研究方案已获机构伦理审查委员会批准。所有人工标注和分歧裁决均由作者完成，未招募外部参与者。

### 数据来源与隐私保护 · Data sources　599–605

DailyDialog (CC BY-NC-SA 4.0) contains dialogues written for English learners (Li et al., 2017). For SpokenWOZ (CC BY-NC 4.0), Si et al. (2023) randomly generated user profiles, including names and phone numbers. They informed participants that their recordings would be publicly available for research.

DailyDialog（CC BY-NC-SA 4.0）收录了为英语学习者编写的对话（Li 等，2017）。Si 等（2023）在构建 SpokenWOZ（CC BY-NC 4.0）时，随机生成了姓名、电话号码等用户资料，并告知参与者，录音将公开供研究使用。

### 研究用途与许可 · Research use　606–610

We used both corpora for noncommercial research. We analyzed only the dialogue text and labeled the speakers A and B. We generated SynthDialog for this study. SmolLM2-135M-Instruct is licensed under Apache 2.0.

我们将这两个语料库用于非商业研究，仅分析对话文本，并用 A 和 B 标记两位说话人。我们为本研究生成了 SynthDialog。SmolLM2-135M-Instruct 采用 Apache 2.0 许可协议。

### 个人画像与信息披露 · Profiling and disclosure　611–617

ADDUCE helps auditors trace what A’s words reveal about B even when B’s turns are hidden. To guard against unauthorized profiling, we recommend restricting access to audit findings. We report aggregate results and use fictional examples and anonymous identifiers. Our planned code release excludes dialogues and per-dialogue inferences.

即使隐藏了 B 的全部发言，审计人员仍可借助 ADDUCE 追溯 A 的哪些话透露了 B 的信息。为避免他人未经授权建立个人画像，我们建议限制对审计结果的访问。我们报告汇总结果，并使用虚构示例和匿名标识符。计划发布的代码不包含对话数据或针对单段对话的推断结果。

### 改写后的残余风险 · Residual risks　618–622

TAPER reduces leakage but may leave sensitive clues or introduce factual errors. Our leakage metric does not capture these errors. We recommend checking edited transcripts for both risks before release.

TAPER 可以减少隐私泄露，但改写后的文本仍可能保留敏感线索，或引入事实错误。我们的隐私泄露指标无法衡量这类错误。建议在发布改写后的对话文本前，同时检查这两类风险。

### 数据来源核对

- [Li et al. (2017), §2.1](https://aclanthology.org/anthology-files/pdf/I/I17/I17-1099.pdf#page=2) 说明 DailyDialog 来自英语学习网站的对话练习。原文没有给出已全面去标识化的保证。
- [Si et al. (2023), Appendix A.1](https://papers.nips.cc/paper/2023/file/7b16688a2b053a1b01474ab5c78ce662-Paper-Datasets_and_Benchmarks.pdf#page=14) 说明姓名、电话号码等资料的生成方式。[Appendix C](https://papers.nips.cc/paper/2023/file/7b16688a2b053a1b01474ab5c78ce662-Paper-Datasets_and_Benchmarks.pdf#page=26) 说明了如何告知参与者录音的用途。

---

## Responsible NLP Checklist · 相关题目

以下为当前论文对应的清单写法，单独填入 OpenReview。A1、D4、E、E1 均选 **Yes**。E 为总题。按照 [ARR 指南](https://aclrollingreview.org/responsibleNLPresearch/)，匿名审稿阶段不披露机构名称。根据 [ARR 关于 AI 辅助的说明](https://aclrollingreview.org/cfp)，E1 已加入本次对伦理段落的修订。

### A1　Potential Risks · 潜在风险　Yes

> Ethical Considerations (p. 9, lines 611–622) discusses unauthorized profiling, residual privacy leakage and factual errors introduced by rewriting. We describe safeguards for reporting and code release and recommend restricting access to audit findings.

第 9 页“伦理考量”第 611–622 行讨论了未经授权的个人画像、残余隐私泄露以及改写可能引入的事实错误。我们说明了报告结果与发布代码时采取的保护措施，并建议限制对审计结果的访问。

### D4　Ethics Review Board Approval · 伦理审查批准　Yes

> An institutional ethics review board approved our study protocol (Ethical Considerations, p. 9, lines 595–598). The authors performed all manual annotation and adjudication without recruiting external participants (Appendix A.4).

本研究方案已获所在机构伦理审查委员会批准（第 9 页“伦理考量”第 595–598 行）。所有人工标注和分歧裁决均由作者完成，未招募外部参与者（附录 A.4）。

### E1　AI Assistance Disclosure · AI 辅助披露　Yes

> We used AI assistants to help write and debug the experimental code, revise the Ethical Considerations section, and translate and draft responses to the Responsible NLP Checklist. The authors take responsibility for the code, the reported results and the contents of this submission.

我们使用 AI 助手协助编写和调试实验代码、修订“伦理考量”一节，以及翻译并起草 Responsible NLP 清单的答复。作者对代码、报告的结果及投稿内容负责。
