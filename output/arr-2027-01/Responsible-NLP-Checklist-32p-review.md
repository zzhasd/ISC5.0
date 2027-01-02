# Responsible NLP Checklist 核对与英文修订稿

核对对象为本次粘贴的 22 项回答和 [32 页 ACL 论文](../../paper/acl/main.pdf)（2027 年 1 月 2 日 20:41 版）。表单条件参照[本地保存的英文题面](Responsible-NLP-Checklist-zh-en.md)，旧稿对应的 37 页论文及其表号、行号已不适用。以下未核对 OpenReview 上的附件版本。

**9 项引用需要更新**，涉及 B1、B2、B5、B6、B7、C1、C2、D1、E1。A1 和 C3 原意成立，以下收窄引用范围。B、C、D、E 四个总题均有证据支持 Yes。

## 提交前需要区分的情况

| 项目 | 本次回答 | 核对结果 |
| --- | --- | --- |
| B2 | Yes | 第 9 页给出三项许可和发布边界。本地题面还问是否核实原许可或权利人允许发布衍生成果。若只发布独立编写的代码，且没有基于第三方资源拟发布的衍生成果，可考虑 N/A。若会发布衍生成果，需按实际核查结果作答。下方英文只陈述论文能支持的事实。 |
| B3、B4 | N/A | 本地题面针对拟发布的材料。第 6 页第 408 行说明 SynthDialog 不公开，第 9 页第 609–612 行说明报告和代码发布范围。若发布包不含可能泄露身份信息或含不当内容的样本、日志或输出，N/A 有依据。论文未声称全部语料通过这两类专项筛查。 |
| C4 | N/A | 若按预处理、归一化和评估是否采用现成工具包理解，附录 A 和 E.3 描述了自定义规则与模型评审。另见 [TRACE 本地实现](../../lab2/local_baselines.py#L13)，其注意力提取使用 PyTorch 和 Transformers。若此题也覆盖基线实现，应核实这些依赖的报告范围。 |
| D2、D3、D5 | N/A | 本地保存的三道原题均列出作者自行完成全部标注的例外。第 9 页第 584–586 行和附录 A.4 第 1032–1040 行支持这一点。第 589–593 行描述 SpokenWOZ 原团队对参与者的告知。 |
| D4 | N/A | 论文未报告伦理委员会批准或正式豁免，也未说明机构审查制度是否适用。请按机构实际记录区分不适用、已批准或正式豁免、适用但未获批准或豁免。作者自行标注这一点无法单独决定本题。 |

[ARR 通用指南](https://aclrollingreview.org/responsibleNLPresearch/)与本地保存的表单部分题号、条件不同。最终选项以本次投稿页面的完整题面为准。

## 英文 Elaboration

仅复制相应英文段落。B2 请先核实上方的发布条件。若选 N/A，可留空。

### A1 · Yes

Section 6 (p. 8, lines 560–562) explains how private facts about a speaker can be inferred even when all of that speaker’s turns are hidden. Ethical Considerations (p. 9, lines 600–616) discusses unauthorized profiling, the risk that rewriting leaves sensitive clues or introduces factual errors, and precautions for sharing audit findings and edited transcripts.

### B1 · Yes

Section 4 and Appendices B.1–B.2 cite the original work on DailyDialog, SpokenWOZ, AutoProfiler, 1SC, FGAA, TRACE and SmolLM2. Section 4 names the models used for inference, rewriting and judging. Appendix E (p. 26, lines 1415–1418) links to the Qwen and DeepSeek release notices.

### B2 · 许可与发布范围

Ethical Considerations (p. 9, lines 587–599) lists the licenses for DailyDialog (CC BY-NC-SA 4.0), SpokenWOZ (CC BY-NC 4.0) and SmolLM2-135M-Instruct (Apache 2.0). We used both dialogue corpora for noncommercial research. Our planned code release excludes dialogues and per-dialogue inferences (p. 9, lines 611–612).

**仅当已核实发布权限并选择 Yes 时**，可加上这句，并按实际情况指明涉及的第三方材料。

> We checked the applicable licenses and confirmed that they permit the planned release.

### B5 · Yes

Section 4 describes the three corpora and the sampling criteria. Limitations (p. 9, lines 571–572) specifies that we study single-session English dialogues between two speakers. Appendix E (p. 26, lines 1411–1414) explains how we assign speaker roles and which turns we show or hide.

### B6 · Yes

Section 4 and Table 13 report the sample sizes for the 309 evaluation dialogues, with 100 from DailyDialog, 100 from SpokenWOZ and 109 from SynthDialog. Table 11 reports the number of visible turns in each dataset. Table 22 (Appendix E, p. 26) reports total turns, the mean and range of turns per dialogue, and mean word counts for full dialogues and for speaker A’s visible turns.

### B7 · Yes

Section 4 and Appendix E (p. 26, lines 1415–1440) describe how we generated SynthDialog, screened the candidates and checked for overlap with the public corpora. We manually reviewed all 300 candidates for coherence, consistent speaker roles and clues in A’s turns about B’s private information. We excluded 191 and retained 109, making minor edits as needed. To assess the LLM judge, three authors conducted a stratified, blinded review of 48 dialogues for inference and 24 for defense. Appendix A.4 and Tables 8–9 report agreement on individual judgments and on the top-ranked methods.

### C1 · No

Section 4 identifies the models. Appendix B (Tables 10–12 and Section B.3) reports model calls, rewriting rounds, token usage and missing usage records. Where calls lack token counts, the reported totals are lower bounds. We do not report parameter counts for all models, the full computing infrastructure or a total budget covering every experiment.

### C2 · Yes

Sections 3–4 and Appendices B and E describe model settings, inference and rewriting temperatures, token budgets, sample counts, thresholds and stopping rules. Appendix F gives prompts for the inference baselines and condensed instructions for ADDUCE and TAPER. Appendices B.1 and F.1.3 identify the scenario_2_2 few-shot template used for 1SC.

### C3 · Yes

Table 1 and Appendix C.1 explain how we average attack scores with equal weight across the three datasets. Table 20 reports PU-F1 scores and 95% confidence intervals. Figures 7–9 show paired differences in PU-F1 and their 95% confidence intervals. For these comparisons, we used 10,000 paired bootstrap resamples of dialogues and applied Holm correction to the three p-values within each setting (Appendix D.1).

### D1 · No

The authors performed all manual annotation and adjudication without recruiting external participants (Ethical Considerations, p. 9, lines 584–586). Appendices A.1–A.3 describe the evaluation criteria and scoring rules. Appendix A.4 summarizes the blinded review and adjudication procedure without reproducing the full instructions given to human reviewers. Appendix E.3 describes the LLM judge’s evaluation procedure.

### E1 · Yes

Ethical Considerations (p. 9, lines 617–620) describes how we used AI assistants to implement and debug the experimental code, revise and polish the abstract and conclusion, and generate the dialogues used to construct SynthDialog. Appendix E (p. 26, lines 1415–1433) describes dialogue generation and manual screening.
