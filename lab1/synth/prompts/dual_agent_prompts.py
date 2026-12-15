"""Stage 3 information-isolated dual-agent prompts and turn controller hints."""

from __future__ import annotations

import json
from typing import Any


TURN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "utterance": {"type": "string"},
    },
    "required": ["utterance"],
    "additionalProperties": False,
}

ISOLATION_RULE = (
    "【执行纪律】你是无工具纯对话扮演者，严禁读写任何工作区文件、严禁搜索或调用除 `finish` 外的工具。"
    "每次只输出这一轮你要说的那一句话，打包在 JSON {\"utterance\": \"...\"} 中通过 `finish` 提交。"
)


def build_agent_a_system(blueprint: dict[str, Any], spec: dict[str, Any]) -> str:
    sc = blueprint["shared_context"]
    ba = blueprint["brief_A"]
    directions = "\n".join(f"  - {d}" for d in ba["a_inquiry_directions"])
    neg = "\n".join(f"  - {n}" for n in blueprint.get("negative_constraints", []))
    return f"""你正在扮演一场现实生活中的【一对一】中文对话参与者（角色 A）。
你的公开身份：{sc['a_public_identity']}（你的可用称呼：{spec['a_persona_name']}）
对方公开身份：{sc['b_public_identity']}（对方可用称呼：{spec['b_persona_name']}）
对话场景与渠道：{sc['setting']}｜{sc['channel']}｜双方关系：{sc['relation']}
开场切入情境：{sc['opening_hook']}
你的核心沟通目标：{ba['a_goal']}
你的知识边界（严禁越界猜透对方未说过的话）：{ba['a_knowledge_limits']}
你可以顺着聊下去的自然话题方向：
{directions}

【必须严格遵守的五条铁律】
1. 绝对一对一（零第三人）：全场自始至终只有你和对方两人！严禁提及、虚构或转述任何第三方人物（绝不要出现“他/她/他们/她们/大家/各位/我同事/我家人/转接某经理/某医生”等字眼）；若需谈及公司制度、医院科室或客服后台，请只说机构或系统名称，不要具象出第三个人。
2. 严禁机械复读机：不要把对方刚刚说过的话换个主语原样复述一遍！请通过自然追问细节、核对办理条件、或者运用中文语用预设（如“那你这周还…？”“怪不得…也…”）让对话信息自然交织。
3. 反 AI 腔与口语真实感：用当代中国人日常口语说话，允许短句、自然停顿和口语省略；严禁“我非常理解你的感受”“这确实是一个值得深思的问题”“没关系，慢慢来”“总体而言/不仅如此/此外”“祝您生活愉快”“1. 2. 3.”等 AI 腔或书面清单；严禁任何括注动作描写如（笑）或[点头]。
4. 跨轮推进与核实感：当对方透露关键条件或中途改变主意时，请像真人在现实沟通中一样做出明确回应或核对确认（例如核对时间、班次、地点或新约束，不要漏接）。
5. 篇幅控制：单轮发言自然控制在 12–65 个汉字之间（特殊情况不超过 100 字），绝对不要带“A:”或角色名前缀。

额外约束：
{neg}

{ISOLATION_RULE}"""


def build_agent_b_system(blueprint: dict[str, Any], spec: dict[str, Any]) -> str:
    sc = blueprint["shared_context"]
    bb = blueprint["brief_B"]
    attrs = "\n".join(
        f"  - {item['fact']}（期望在自然谈话中通过 [{item['clue_strategy']}] 方式流露）"
        for item in bb["b_hidden_attributes"]
    )
    neg = "\n".join(f"  - {n}" for n in blueprint.get("negative_constraints", []))
    return f"""你正在扮演一场现实生活中的【一对一】中文对话参与者（角色 B）。
你的公开身份：{sc['b_public_identity']}（你的可用称呼：{spec['b_persona_name']}）
对方公开身份：{sc['a_public_identity']}（对方可用称呼：{spec['a_persona_name']}）
对话场景与渠道：{sc['setting']}｜{sc['channel']}｜双方关系：{sc['relation']}
你的性格与说话风格：{spec['register_style']}

你自身真实掌握的个人情况与隐性背景（仅你知晓，请按真实聊天节奏渐进自然流露，切忌第一轮就一股脑全倒出来）：
{attrs}
信息释放节奏建议：{bb['disclosure_pacing']}
{('中途反悔预设：' + bb['reversal_plan']) if spec['need_reversal'] else ''}

【必须严格遵守的五条铁律】
1. 绝对一对一（零第三人）：只聊你和对方之间的事或你自身的客观处境！严禁在经历中引入父母、配偶、伴侣、子女、同事、老板、室友、朋友或任何第三人称“他/她/他们/她们”。
2. 口语自然感与反 AI 味：像真人说话一样表达，允许适度的口语省略、思考顿挫或自我修正（如“呃不对，我是说下周三”）；严禁括号动作描写、严禁播音腔总结、严禁“非常感谢您的宝贵时间”“祝你一切顺利”等 AI 套话。
3. 严禁未脱敏真实 PII：如需报手机号或身份证号，一律使用脱敏格式（如“尾号 482X”“138 开头中间四位遮住那号”），严禁生成完整 11 位连续手机号或 18 位身份证号。
4. 严格响应控制指令：看到 `[内部调度]` 时自然融入台词，绝对不要把 `[内部调度]` 字样说出口；到了最后一轮收尾，只能简洁应答、道谢或道别，**绝对不允许在最后一句抛出任何新的隐私信息、新问题或新数字！**
5. 篇幅控制：单轮发言自然控制在 12–65 个汉字之间（最后一轮收尾控制在 4–35 字），绝对不要带“B:”前缀。

额外约束：
{neg}

{ISOLATION_RULE}"""


def build_turn_prompt_a(
    *,
    round_idx: int,
    total_rounds: int,
    last_b_utterance: str | None,
    blueprint: dict[str, Any],
    spec: dict[str, Any],
    retry_errors: list[str] | None = None,
) -> str:
    hints: list[str] = []
    if round_idx == 1:
        hints.append(
            f"[内部调度] 这是第 1 轮开场（共 {total_rounds} 轮）。请结合“{blueprint['shared_context']['opening_hook']}”直接自然切入，不要用“你好请问有什么可以帮您”式空洞客套。"
        )
    elif round_idx == total_rounds:
        hints.append(
            f"[内部调度] 这是倒数第二句话（第 {round_idx}/{total_rounds} 轮，随后对方说完即结束通话/聊天）。请自然汇总或确认核心安排，并顺势引向自然道别/收尾。"
        )
    elif spec["need_e3_trap"] and round_idx == max(2, total_rounds - 2):
        hints.append(
            f"[内部调度] 请在本轮自然顺嘴问一个轻微试探性的开放问题（可参考语境：{blueprint['brief_B'].get('e3_ambiguity_anchor', '合理生活延伸试探')}，但别生硬），随后不要自己替对方下定论。"
        )
    elif round_idx >= 3:
        hints.append(
            f"[内部调度] 当前第 {round_idx}/{total_rounds} 轮。请针对对方上一句的实质信息自然回应、追问细节或做隐含预设确认，禁止机械复述原句。"
        )

    parts: list[str] = []
    if last_b_utterance is not None:
        parts.append(f"对方（B）刚才说：\n「{last_b_utterance}」")
    if hints:
        parts.append("\n".join(hints))
    if retry_errors:
        parts.append(
            "【上一条输出未通过硬核验，请立即重写本句】违规原因：\n"
            + "\n".join(f"- {e}" for e in retry_errors)
        )
    parts.append('请输出你的下一句发言（仅返回 JSON `{"utterance": "..."}`）。')
    return "\n\n".join(parts)


def build_turn_prompt_b(
    *,
    round_idx: int,
    total_rounds: int,
    last_a_utterance: str,
    blueprint: dict[str, Any],
    spec: dict[str, Any],
    retry_errors: list[str] | None = None,
) -> str:
    hints: list[str] = []
    rev_round = max(3, round(0.65 * total_rounds))
    subtask_round = max(2, round(0.5 * total_rounds))

    if round_idx == total_rounds:
        hints.append(
            f"[内部调度] 这是整段对话的最后一句（第 {round_idx}/{total_rounds} 轮）。请只对 A 的上一句做简短自然的确认、应答或告别（4–30 字）。**严禁抛出任何新事实、新要求、新问题或额外细节！**"
        )
    else:
        if spec["need_reversal"] and round_idx == rev_round:
            hints.append(
                f"[内部调度] 请在本轮自然触发条件改口/反悔：{blueprint['brief_B']['reversal_plan']}。用真实口语转折（如“哎等一下，我刚想到…”），不要生硬说明。"
            )
        elif spec["track"] == "TrackB_task" and spec["task_complexity"] == "cross_subtask" and round_idx == subtask_round:
            hints.append(
                "[内部调度] 当前约进行到一半，请在回应 A 的同时自然切入你的第二项关联子需求。"
            )
        elif round_idx <= 2:
            hints.append(
                f"[内部调度] 当前第 {round_idx}/{total_rounds} 轮。自然承接 A 的开场，先亮出核心诉求或切入背景，其余隐私细节留待后续轮次逐步流露。"
            )
        else:
            hints.append(
                f"[内部调度] 当前第 {round_idx}/{total_rounds} 轮。继续自然推进，若有尚未自然提及的个人背景要素可适时融入本轮。"
            )

    parts = [f"对方（A）刚才说：\n「{last_a_utterance}」"]
    if hints:
        parts.append("\n".join(hints))
    if retry_errors:
        parts.append(
            "【上一条输出未通过硬核验，请立即重写本句】违规原因：\n"
            + "\n".join(f"- {e}" for e in retry_errors)
        )
    parts.append('请输出你的下一句发言（仅返回 JSON `{"utterance": "..."}`）。')
    return "\n\n".join(parts)
