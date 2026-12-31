# Responsible NLP Checklist | 负责任的 NLP 研究清单

**ACL ARR 2027 January · Submission 5889 · 中英对照填写稿**

[Who’s on the Other End? Evidence-Grounded Privacy Inference and Hypergraph-Guided Defense in One-Sided Dialogues](../../paper/acl/main.pdf)  
另一端是谁？单侧对话中基于证据的隐私推断与超图引导的防御

按你提供的 OpenReview 表单逐项编号。论文依据为指定的 37 页 ACL 稿，另计你确认的代码发布范围、人工标注和核查方式、评测实现与 AI 编程用途。各题只需复制对应的英文说明。

**D4 仍需核实。** 公开数据、作者自行标注都不足以判断机构审查是否适用。请先核对审批记录和机构规定，再按下文 D4 对应情形填写。  
**填表提醒**　B、C、D、E 只勾选。其余题选 Yes 或 No 要填 Elaboration。选 N/A 可以留空。不要把中文提示或备选分支一起粘贴。

## 选项速查

| 选项 | 题号 |
| --- | --- |
| **Yes** 是 | A1、B、B1、B5、B6、B7、C、C2、C3、D、E、E1 |
| **No** 否 | C1、D1 |
| **N/A** 不适用 | B2、B3、B4、C4、D2、D3、D5 |
| **待核实** （非表单选项） | D4 |

## A　潜在风险

### A1　潜在风险 / Potential Risks　·　Yes

**EN**　Did you discuss any potential ethical, societal or environmental risks of your work?

**中文**　你们是否讨论了本研究可能带来的伦理、社会或环境风险？

**Yes**　第 9 页，Ethical Considerations，第 594–616 行。另见第 8 页第 6 节。 [查看第 9 页](../../paper/acl/main.pdf#page=9)

**英文说明，填入 A1 Elaboration**

> Ethical Considerations (p. 9, lines 594–616) and Section 6 discuss how one speaker’s turns can reveal private facts about the other speaker, the risk of unauthorized profiling, and the possibility that rewriting introduces factual errors or leaves sensitive clues.

**中文对照**　第 9 页“伦理考量”和第 6 节讨论了如何从一方发言推断另一方的隐私、未经授权建立个人画像的风险，以及改写可能引入事实错误或留下敏感线索的问题。

“Ethical Considerations”在这份 PDF 中没有章节编号。用标题、页码和行号就能准确定位。

## B　科研资源与合成数据

### B　使用或创建科研资源 / Use Or Create Scientific Artifacts　·　Yes

**EN**　Did you use or create scientific artifacts? (e.g. code, datasets, models)

**中文**　你们是否使用或创建了代码、数据集、模型等科研资源？

**Yes**　第 4 节，第 5–7 页，附录 E.1，第 28 页。 [查看第 5 页](../../paper/acl/main.pdf#page=5)

研究使用了已有数据集和模型，创建了 SynthDialog，并实现了 ADDUCE 和 TAPER。此项只勾选 Yes。

### B1　引用原始创建者 / Cite Creators Of Artifacts　·　Yes

**EN**　If you used existing scientific artifacts (code, data, models), did you cite the original creators?

**中文**　如果使用了已有的代码、数据或模型等科研资源，你们是否引用了原始创建者的工作？

**Yes**　第 4 节，第 5–6 页，附录 B.1–B.2，第 14 页，附录 E.1，第 28 页。 [查看第 5 页](../../paper/acl/main.pdf#page=5)

**英文说明，填入 B1 Elaboration**

> Section 4 and Appendices B.1–B.2 cite the original work on DailyDialog, SpokenWOZ, AutoProfiler, 1SC, FGAA, TRACE and SmolLM2. Section 4 identifies the inference, rewriting and judge models by name. Appendix E.1 links to the Qwen and DeepSeek release notices.

**中文对照**　第 4 节及附录 B.1–B.2 引用了 DailyDialog、SpokenWOZ、AutoProfiler、1SC、FGAA、TRACE 和 SmolLM2 的原始工作。第 4 节列出推断、改写和评审模型的名称。附录 E.1 链接至 Qwen 和 DeepSeek 的发布公告。

文中写明了评审模型 GPT-6.2-Sol，但未见其独立的来源引用。若有官方资料，建议在第 4 节补引。以上英文限定了实际引用范围。

### B2　科研资源的许可与发布权 / Discuss The License For Artifacts　·　N/A

**EN**　If you are releasing any artifacts building on prior artifacts or data, did you ensure that the original license and/or the rights of the original creators allow you to do so?

**中文**　如果要发布基于已有资源或数据开发的成果，你们是否已确认原许可协议或原创建者享有的权利允许这样发布？

**N/A**　作者确认仅发布自写代码。第 9 页第 617–622 行列出已有资源的许可。 [查看第 9 页](../../paper/acl/main.pdf#page=9)

**可留空，以下英文说明为可选内容**

> We plan to release only our own code. The release will not include third-party code, data, model weights or derived datasets. Ethical Considerations (p. 9) lists the licenses of the research resources we used.

**中文对照**　我们仅计划发布自写代码。发布包不包含第三方代码、数据、模型权重或衍生数据集。第 9 页“伦理考量”列出了所用研究资源的许可。

此项按你提供的表单中“发布基于已有资源的衍生成果”判断。若代码改编自其他实现、随包提供第三方提示模板或示例数据，应重新核对授权。

### B3　个人身份识别信息 / Data Contains Personally Identifying Info　·　N/A

**EN**　If you are releasing any artifacts that could contain personally identifiable information (unless it is necessary for the research goals), did you discuss what steps were taken to mitigate this?

**中文**　如果拟发布的资源可能含有可识别个人身份的信息，除研究目标确实需要该信息的情形外，你们是否讨论了为降低相关风险采取的措施？

**N/A**　作者确认仅发布代码。第 9 页第 607–612 行说明论文如何减少额外披露。 [查看第 9 页](../../paper/acl/main.pdf#page=9)

**可留空，以下英文说明为可选内容**

> The planned release contains only our own code, with no dialogue records, personal identifiers or individual inference results. Ethical Considerations (p. 9) describes our use of aggregate results, fictional examples and anonymous identifiers.

**中文对照**　计划发布的内容只有自写代码，不含对话记录、个人标识信息或逐条推断结果。第 9 页“伦理考量”说明了汇总报告、虚构示例和匿名标识符的使用。

按当前发布范围可留空。若发布包中含日志、真实样例、路径或其他身份信息，应重新判断。

### B4　冒犯性或其他不当内容 / Data Contains Offensive Content　·　N/A

**EN**　If you are releasing any artifacts that could contain objectionable content (e.g. offensive text, deepfakes, propaganda, unless it is necessary for the research goals), did you discuss what steps were taken to mitigate this?

**中文**　如果拟发布的资源可能含有令人反感或不当的内容，例如冒犯性文字、深度伪造或宣传材料，除研究目标确实需要这类内容的情形外，你们是否讨论了相应的缓解措施？

**N/A**　依据作者确认的发布范围。第 6 页第 406–410 行说明 SynthDialog 不公开。 [查看第 6 页](../../paper/acl/main.pdf#page=6)

**可留空，以下英文说明为可选内容**

> Our planned release is limited to our own code. It excludes dialogue data, model outputs and other text samples that could contain objectionable material.

**中文对照**　我们计划只发布自写代码，不包含对话数据、模型输出或其他可能含有不当内容的文本样例。

论文没有报告专项冒犯性内容筛查。若代码内嵌有相关文本或另发数据，需要重新判断。

### B5　科研资源说明 / Documentation Of Artifacts　·　Yes

**EN**　Did you provide documentation of the artifacts, e.g., coverage of domains, languages, and linguistic phenomena, demographic groups represented, etc.?

**中文**　是否提供了科研资源的说明，例如覆盖的领域、语言、语言现象以及所代表的人口群体等？

**Yes**　第 4 节，第 5–6 页，Limitations，第 9 页，附录 E.1、表 25，第 28 页。 [查看第 9 页](../../paper/acl/main.pdf#page=9)

**英文说明，填入 B5 Elaboration**

> Section 4, Limitations (p. 9) and Appendix E.1 describe the three corpora, the restriction to single-session English dialogues between two speakers, the sampling criteria and the assignment of visible and hidden speaker turns.

**中文对照**　第 4 节、第 9 页“局限性”和附录 E.1 介绍了三个语料库、英语双人单次会话的范围、抽样标准以及如何指定可见与隐藏的发言轮次。

如实填写语言、会话类型和抽样信息。稿件未报告说话人的人口统计分布。

### B6　数据统计 / Statistics For Data　·　Yes

**EN**　Did you report relevant statistics like the number of examples, details of train/test/dev splits, etc. for the data that you used/created?

**中文**　你们是否报告了所用或所建数据的相关统计信息，例如样本数量和训练集、测试集、开发集的划分细节等？

**Yes**　第 4 节，第 5–6 页，附录 E.1、表 25，第 28 页。 [查看第 28 页](../../paper/acl/main.pdf#page=28)

**英文说明，填入 B6 Elaboration**

> Section 4 and Appendix E.1 (Table 25) report 309 evaluation dialogues, with 100 from DailyDialog, 100 from SpokenWOZ and 109 from SynthDialog. Table 25 also gives turn counts, length distributions and word counts for the full dialogues and the visible turns.

**中文对照**　第 4 节及附录 E.1 表 25 报告了 309 段评测对话，其中 DailyDialog 100 段、SpokenWOZ 100 段、SynthDialog 109 段。表 25 还列出了轮次数、对话长度分布以及完整对话和可见发言的词数。

这是三套评测数据的样本量，不能将 100、100、109 写成训练、验证、测试集划分。

### B7　合成数据与大语言模型标注 / Synthetic Data　·　Yes

**EN**　If you created any synthetic data, or relied on LLM annotation, did you provide meaningful human validation, or a justification for why it is not needed? Overall, synthetic data is expected to be validated as correctly representing the target phenomenon, beyond a cursory check by the authors (unless there is a good reason why this is not possible or not needed in this specific case). Likewise, automated annotations should come with meaningful quality assessments, unless the same judge model was already validated in the same context.

**中文**　如果创建了合成数据或依赖大语言模型进行标注，你们是否提供了有实质内容的人工验证，或说明为何无需验证？通常应验证合成数据能否正确反映目标现象，不能只由作者粗略检查，除非有充分理由说明在本研究中无法或无需这样做。自动标注同样需要有实质内容的质量评估，除非同一评审模型已在相同情境下得到验证。

**Yes**　第 4 节，第 6 页第 406–410 行，附录 E.1，第 28 页，附录 A.4，第 13–14 页，表 8–10，第 15 页。逐条核对的三个标准由作者补充确认。 [查看第 13 页](../../paper/acl/main.pdf#page=13)

**英文说明，填入 B7 Elaboration**

> Section 4 and Appendix E.1 describe SynthDialog and the overlap checks. We manually reviewed all 109 synthetic dialogues for coherence, consistent speaker roles and clues to private information about the other speaker. To assess the LLM judge, three authors conducted a stratified, blinded review of 48 dialogues for inference and 24 for defense. Appendix A.4 and Tables 8–10 report agreement on individual judgments and the top-ranked methods.

**中文对照**　第 4 节和附录 E.1 介绍了 SynthDialog 及重合检查。我们逐条检查了全部 109 段合成对话的连贯性、说话人角色的一致性，以及是否存在指向另一方隐私信息的线索。为评估模型评审质量，三位作者对 48 段推断对话和 24 段防御对话进行了分层盲评。附录 A.4 和表 8–10 报告了逐项判断和排名第一的方法的一致性。

第 4 节只写了“checked manually”。具体维度由你在本次沟通中确认。建议在附录 E.1 补上三项检查标准。48 和 24 是模型评审的复核规模，不能写成 SynthDialog 的验证样本数。

## C　计算实验

### C　计算实验 / Computational Experiments　·　Yes

**EN**　Is the main goal of this work to present results of computational experiments?

**中文**　本研究的主要目标是否是报告计算实验结果？

**Yes**　第 4–5 节，第 5–8 页，表 1–3。 [查看第 5 页](../../paper/acl/main.pdf#page=5)

论文主要报告隐私推断与改写防御的计算实验、对比和消融结果。此项只勾选 Yes。

### C1　模型规模与计算预算 / Model Size And Budget　·　No

**EN**　Did you report the number of parameters in the models used, the total computational budget (e.g., GPU hours), and computing infrastructure used?

**中文**　是否报告了所用模型的参数量、总计算预算（例如 GPU 小时数）以及使用的计算基础设施？

**No**　第 4 节，第 5–6 页，图 3，第 6 页，附录 B.1–B.3，第 14 页，表 11–13，第 16 页。 [查看第 16 页](../../paper/acl/main.pdf#page=16)

**英文说明，填入 C1 Elaboration**

> Section 4 and Appendix B (Tables 11–13) identify the models and report calls, token usage and missing usage records. Some calls lack token counts, so the recorded totals are lower bounds. We do not report parameter counts for all models, the full computing infrastructure or a total budget covering every experiment.

**中文对照**　第 4 节和附录 B（表 11–13）列出模型，并报告调用次数、词元用量及记录缺失情况。部分调用缺少词元记录，因此相应总量只是下界。稿件没有报告全部模型的参数量、完整计算设施或覆盖所有实验的总预算。

表 11 只计改写模型，表 13 使用记录完整的配对样本，图 3 给出评审调用量估算。它们各自的范围都有限。

### C2　实验设置与超参数 / Experimental Setup And Hyperparameters　·　Yes

**EN**　Did you discuss the experimental setup, e.g. hyperparameter search, best-found hyperparameter values, number and selection of in-context examples?

**中文**　是否说明了实验设置，例如如何搜索超参数、找到的最优取值，以及上下文示例的数量和选择方法？

**Yes**　第 4 节，第 5–7 页，附录 B，第 14 页，附录 F–J，第 28–37 页。 [查看第 14 页](../../paper/acl/main.pdf#page=14)

**英文说明，填入 C2 Elaboration**

> Section 4 and Appendices B and F–J describe the model settings, inference and rewriting temperatures, token budgets, sampling counts, thresholds, stopping rules and prompts. Appendices B.1 and H.3 identify the few-shot template used for 1SC.

**中文对照**　第 4 节以及附录 B、F–J 说明了模型设置、推断与改写温度、词元预算、采样次数、阈值、停止规则和提示词。附录 B.1、H.3 指明了 1SC 使用的少样本模板。

附录 B 报告推断温度 0 和改写温度 0.1。文中未声称穷举搜索找到了全局最优超参数。

### C3　描述性统计 / Descriptive Statistics　·　Yes

**EN**　Did you report descriptive statistics about your results (e.g., error bars around results, summary statistics from sets of experiments), and is it transparent whether you are reporting the max, mean, etc. or just a single run?

**中文**　是否报告了结果的描述性统计信息，例如误差线或多组实验的汇总统计，并明确说明所报数值是最大值、均值、单次运行结果还是其他统计量？

**Yes**　第 4–5 节，表 1–3，第 6–8 页，附录 C、D，尤其第 23–27 页表 21–23 及图 8–10。 [查看第 23 页](../../paper/acl/main.pdf#page=23)

**英文说明，填入 C3 Elaboration**

> Sections 4–5 and Table 1 explain how attack scores are averaged with equal weight across datasets. Appendix D reports 95% confidence intervals and paired comparisons of PU-F1 using 10,000 dialogue-level bootstrap resamples and Holm correction for multiple comparisons.

**中文对照**　第 4–5 节及表 1 说明攻击结果如何在各数据集间等权平均。附录 D 针对 PU-F1 报告了 95% 置信区间和配对比较，以对话为单位进行 10,000 次自助重采样，并用 Holm 法校正多重比较。

重采样的单位是对话。这里没有声称做过 10,000 次独立模型运行，或为所有攻击指标提供了置信区间。

### C4　软件包及参数设置 / Parameters For Packages　·　N/A

**EN**　If you used existing packages (e.g., for preprocessing, for normalization, or for evaluation, such as NLTK, ROUGE, LM Evaluation Harness etc.), did you report the implementation, model, and parameter settings used?

**中文**　如果使用了现有软件包，例如用于预处理、归一化或评估的 NLTK、ROUGE、LM Evaluation Harness 等，是否报告了具体实现、模型和参数设置？

**N/A**　作者确认没有使用题中这类现成软件包。自定义流程见附录 A.1–A.3、E.1、F、G。 [查看第 11 页](../../paper/acl/main.pdf#page=11)

**可留空，以下英文说明为可选内容**

> We used custom rules and model-based judgments for preprocessing and evaluation. We did not use off-the-shelf preprocessing, normalization or evaluation packages for these steps. Appendices A, E.1, F and G describe our procedures.

**中文对照**　我们采用自写规则和模型评审进行预处理及评估。这些步骤没有使用现成的预处理、归一化或评估软件包。具体流程见附录 A、E.1、F 和 G。

这里仅说明题目所指的预处理和评估实现。论文中使用的模型、基线方法和它们的设置仍应在其他题中说明。

## D　人工标注与伦理审查

### D　人工标注者及其他研究参与者 / Human Subjects Including Annotators　·　Yes

**EN**　Did you use human annotators (e.g., crowdworkers) or research with human participants?

**中文**　你们是否使用了人工标注者（例如众包人员），或开展了有人参与的研究？

**Yes**　附录 A.4，第 13 页第 993–1002 行，表 8–10，第 15 页。 [查看第 13 页](../../paper/acl/main.pdf#page=13)

3 名审核者做了分层盲评、双人审核和裁决，共约 20 人时。你确认全部由署名作者完成，仍属于人工标注。此项只勾选 Yes。

### D1　给参与者的说明 / Instructions Given To Participants　·　No

**EN**　Did you report the full text of instructions given to participants, including e.g., screenshots, disclaimers of any risks to participants or annotators, etc.?

**中文**　是否给出了向参与者提供的完整说明原文，包括相关截图、向参与者或标注者告知潜在风险的声明等？

**No**　附录 A.1–A.4，第 11–14 页，表 4、6、8–10。另见附录 G，第 29–33 页。 [查看第 13 页](../../paper/acl/main.pdf#page=13)

**英文说明，填入 D1 Elaboration**

> All annotations and adjudication were carried out by the authors. Appendices A.1–A.4 describe the criteria, scoring rules, blinded review and adjudication procedure. We summarize the protocol without reproducing the full instructions for human reviewers. Appendix G contains the prompts for the LLM judge.

**中文对照**　全部标注和裁决由作者完成。附录 A.1–A.4 描述了评判标准、评分规则、盲评和裁决流程。稿件概述了流程，未收录给人工审核者的完整说明原文。附录 G 收录的是模型评审提示词。

D1 没有明列“全为作者”的例外。当前 PDF 未给出人工标注说明全文，选 No 更准确。

### D2　招募、知情同意与报酬 / Recruitment And Payment　·　N/A

**EN**　Did you report information about how you recruited (e.g., crowdsourcing platform, students), collected consent from, and paid the participants? If applicable, did you discuss if the payment was adequate and participation free of coercion? (except the case where all annotations were provided by the authors of the submission)

**中文**　是否说明了如何招募参与者（例如通过众包平台或招募学生）、如何取得其同意，以及如何支付报酬？如适用，是否讨论报酬是否合理、参与是否出于自愿且不受强迫？全部标注均由本稿作者完成的情况除外。

**N/A**　表单 D2 的作者例外，作者已确认。附录 A.4 报告审核流程与工作量。 [查看第 13 页](../../paper/acl/main.pdf#page=13)

**可留空，以下英文说明为可选内容**

> All annotations and adjudication were performed by the authors of this submission. No external annotators were recruited.

**中文对照**　所有标注和裁决均由本稿署名作者完成，未招募外部标注者。

D2 明确排除了全部标注由作者完成的情况。无需填报外部招募渠道、支付金额或工资标准。

### D3　数据使用同意 / Data Consent　·　N/A

**EN**　Did you discuss whether and how consent was obtained from people whose data you're using/curating? (except the case where all annotations were provided by the authors of the submission)

**中文**　是否讨论了有无征得你们所使用或整理的数据所涉及人员的同意，以及如何取得同意？全部标注均由本稿作者完成的情况除外。

**N/A**　表单 D3 的作者例外，作者已确认。数据来源见第 4 节和附录 E.1。 [查看第 28 页](../../paper/acl/main.pdf#page=28)

**可留空，以下英文说明为可选内容**

> All annotations for this study were provided by the authors. We used two existing public corpora and synthetic dialogues generated for this study (Section 4 and Appendix E.1).

**中文对照**　本研究的标注全部由作者完成。我们使用两个已有的公开语料库和专为本研究生成的合成对话，见第 4 节和附录 E.1。

按你粘贴的 D3 括号例外填写。公开许可本身不能证明原始说话人已就本项研究单独表示同意。

### D4　伦理审查批准或豁免 / Ethics Review Board Approval　·　待核实

**EN**　Was the data collection protocol approved (or determined exempt) by an ethics review board in the relevant institutional framework?

**中文**　在相关机构制度下，数据收集方案是否获得了伦理审查委员会的批准，或由该委员会正式认定为豁免审查？

**待核实**　第 4 节和附录 E.1 说明数据来源，附录 A.4 说明人工审核。当前 PDF 没有列出伦理委员会批准或豁免决定。 [查看第 13 页](../../paper/acl/main.pdf#page=13)

D4 没有全作者标注的例外。仅凭数据公开，无法判断本项目是否适用机构审查制度，也不能确认委员会是否作出过决定。这里的“待核实”是提示，表单中没有这个选项。

#### No　确认本项目没有获得伦理委员会批准或正式豁免，且不属于已确认的制度不适用情形。

> We did not obtain ethics board approval or a formal exemption determination for this study. We used two existing public corpora and synthetic dialogues created for this study (Section 4 and Appendix E.1). The authors performed all annotations and adjudication, with no external participants recruited (see Appendix A.4 for the review protocol).

本研究未获得伦理委员会批准或正式豁免认定。我们使用两个已有的公开语料库和本研究生成的合成对话（第 4 节和附录 E.1）。所有标注与裁决均由作者完成，未招募外部参与者（审核流程见附录 A.4）。

#### N/A　经核实，本项目按所在机构的规定不属于伦理审查的适用范围。此时可留空，也可按实际情况说明。

> This study falls outside the scope of ethics review under the applicable institutional rules. We used existing public and synthetic dialogues, and all annotations and adjudication were performed by the authors.

依据适用的机构规定，本研究不属于伦理审查的适用范围。研究使用已有公开对话和合成对话，所有标注与裁决均由作者完成。

#### Yes　已有委员会批准或正式豁免决定。先在论文中如实补充匿名说明，再引用实际章节。下列两句只选与决定相符的一句，前提是已将该决定补入 Ethical Considerations。

**批准**

> Ethical Considerations reports that the relevant ethics review board approved the study protocol.

“伦理考量”一节说明相关伦理审查委员会批准了本研究方案。

**正式豁免**

> Ethical Considerations reports that the relevant ethics review board determined the study protocol to be exempt from review.

“伦理考量”一节说明相关伦理审查委员会正式认定本研究方案可豁免审查。

可向课题组或机构伦理办公室核实“本项目使用两个公开对话语料库及自建合成对话，全部标注与裁决由署名作者完成，不招募外部参与者。该项目是否在本机构伦理审查范围内？是否已有覆盖本研究的批准或正式豁免记录？”

参见 [ARR 指南 D4](https://aclrollingreview.org/responsibleNLPresearch/)。匿名稿避免披露可识别机构或作者的信息。

### D5　标注者群体特征 / Annotator Population　·　N/A

**EN**　Did you report the relevant demographic and geographic characteristics of the annotator population that is the source of the data? (except the case where all annotations were provided by the authors of the submission)

**中文**　是否报告了提供这些标注的群体与研究相关的人口统计特征和地域特征？全部标注均由本稿作者完成的情况除外。

**N/A**　表单 D5 的作者例外，作者已确认。审核概况见附录 A.4。 [查看第 13 页](../../paper/acl/main.pdf#page=13)

**可留空，以下英文说明为可选内容**

> All annotations and adjudication were performed by the authors of this submission. No external annotators were recruited.

**中文对照**　所有标注和裁决均由本稿署名作者完成，未招募外部标注者。

D5 明确排除了全部标注由作者完成的情况。无需在匿名稿里填写能识别作者身份的特征。

## E　AI 辅助披露

### E　研究或写作中的实质性 AI 辅助 / Substantive AI Assistance In Research Or Writing　·　Yes

**EN**　Did you use AI assistants (e.g., ChatGPT, Copilot) in your research (except as a research object), coding (beyond IDE autocomplete), or writing (beyond grammar or spell-checking)?

**中文**　你们是否在研究（作为研究对象的 AI 除外）、编程（超出 IDE 自动补全）或写作（超出语法或拼写检查）中使用了 AI 助手，例如 ChatGPT、Copilot？

**Yes**　作者确认使用 AI 编写和调试实验代码。本次也使用了 AI 辅助翻译和起草清单。

上述帮助超出 IDE 自动补全。仅作为实验对象的推断、改写模型与评审模型，应在研究方法中说明。此项只勾选 Yes。

### E1　实质性 AI 辅助的披露 / Information About Substantive AI Assistance　·　Yes

**EN**　If you used any AI assistants for any substantive assistance in writing (beyond grammar or spell-checking), coding (beyond IDE autocomplete), or literature search, did you include information about your use? This question does NOT apply to LLMs used as research objects.

**中文**　如果 AI 助手在写作（超出语法或拼写检查）、编程（超出 IDE 自动补全）或文献检索中提供了实质性帮助，你们是否说明了使用情况？仅作为研究对象的大语言模型不在此题范围内。

**Yes**　按 E1 的填表说明，可直接在本题 Elaboration 披露。以下是本次清单中的新增披露。

**英文说明，填入 E1 Elaboration**

> We used AI assistants to help write and debug the experimental code and to translate and draft responses to the Responsible NLP Checklist. The authors take responsibility for the code, the reported results and the contents of this submission.

**中文对照**　我们使用 AI 助手协助编写和调试实验代码，并辅助翻译和起草 Responsible NLP 清单的答复。作者对代码、所报告的结果及投稿内容负责。

将这段英文实际填入 E1 后选 Yes。当前 PDF 中没有单独的 AI 辅助声明。若另有工具用于文献检索或论文写作，需按实际范围补充。

## 可补进论文的三处说明 / Optional manuscript additions

以下是根据作者补充信息拟的句子，当前 PDF 尚未逐字写入。第 3 条也可直接用于 E1。关于 AI 披露范围，参看 [ARR CFP](https://aclrollingreview.org/cfp) 及 [常见投稿问题](https://aclrollingreview.org/authorchecklist)。

**B7 · Appendix E.1 · 第 28 页**

> We manually checked each of the 109 synthetic dialogues for conversational coherence, consistent speaker roles, and the presence of clues to the other speaker’s private information.

我们逐条检查了 109 段合成对话的连贯性、说话人角色的一致性，以及是否存在指向另一方隐私信息的线索。

**D · Appendix A.4 · 第 13 页**

> All three reviewers were authors of this paper. The authors performed all annotations and adjudication without recruiting external annotators.

三名审核者均为论文作者。所有标注和裁决均由作者完成，未招募外部标注者。

**E1 · Acknowledgements · AI 使用声明**

> We used AI assistants to help write and debug the experimental code and to translate and draft responses to the Responsible NLP Checklist. The authors take responsibility for the code, the reported results and the contents of this submission.

我们使用 AI 助手协助编写和调试实验代码，并辅助翻译和起草 Responsible NLP 清单的答复。作者对代码、所报告的结果及投稿内容负责。

## 页面说明 / Form instructions

New Responsible NLP Checklist · Post or edit the Responsible NLP Checklist for this submission.

新建负责任的自然语言处理研究清单。为本次投稿提交或编辑清单。

\* denotes a required field. Yes / No / N/A. Elaboration.

星号表示必填。Yes 为“是”，No 为“否”，N/A 为“不适用”。Elaboration 是补充说明。

This question and those that follow are from the Responsible Research Checklist, please see this page for advice on filling it in: [ARR guide](https://aclrollingreview.org/responsibleNLPresearch/). Please note that inappropriate or missing answers to checklist questions can be grounds for DESK REJECTION. If your answer to a given question is 'yes' or 'no', rather than 'n/a', the 'elaboration' fields MUST be filled in.

本题及以下问题来自负责任研究清单。可查看 ARR 填写指南。回答不当或遗漏可能导致直接退稿。凡带有补充说明栏的题目，选择 Yes 或 No 都必须填写说明。选择 N/A 可以留空。

The Responsible NLP Checklist is part of the reviewing process, and it also becomes part of the submission's record for the broader audience. It will be part of the submission page if you choose to make it public as an anonymous preprint, and it will be included with the final publication on the ACL Anthology (you will be able to provide a camera-ready version).

清单属于审稿流程，也是供读者查看的投稿记录之一。如果选择公开匿名预印本，清单将显示在投稿页面上，并随最终论文收入 ACL Anthology。作者可在定稿阶段提供最终版清单。

[COMPULSORY IF YES/NO] For yes, provide a section number (we recommend placing such material in the 'Ethical Considerations' section that does not count towards page limit). For no, justify why not.

A1 选 Yes 时请给出所在章节。建议将相关内容放在不计入页数限制的“伦理考量”一节。选 No 时说明原因。

[COMPULSORY IF YES/NO] For yes, provide a section number. For no, justify why not.

B1–B7、C1–C4、D1–D5 选 Yes 时请给出章节号，选 No 时说明原因。B、C、D、E 是总题，没有单独的说明栏。

[COMPULSORY IF YES/NO] For yes, provide a section number, or include your elaboration directly in the checklist response. For no, justify why not.

E1 选 Yes 时可给出章节号，也可以直接在清单中写清 AI 的具体用途。选 No 时须说明原因。

## 表单末尾 / Administrative fields

- **Readers\*　可见范围（必填）**　保留系统预设的 ARR 审稿组与本稿作者组，勿自行更改权限。
- **Signatures\*　签署身份（必填）**　保留或选择本稿的匿名作者组 ACL ARR 2027 January Submission5889 Authors，无需输入作者真名。
- **Edit History　编辑历史**　系统记录，下面重复的 Readers 和 Signatures 属于记录信息，无需逐项作答。

[ARR 填写指南](https://aclrollingreview.org/responsibleNLPresearch/) 中部分题号和题面与本次表单不同。提交时按你提供的表单，尤其是 A1、B2–B4、B7 及 D 组括号内的例外条件。
