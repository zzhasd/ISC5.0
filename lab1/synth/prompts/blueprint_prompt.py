"""Stage 2 asymmetric character & plot blueprint prompts and strict JSON schema."""

from __future__ import annotations

import json
from typing import Any


ISOLATION_ADDENDUM = (
    "CRITICAL EXECUTION RULE: You are running as a strictly stateless generator. "
    "NEVER read workspace files, NEVER run commands, NEVER search the web, and NEVER call any tool other than `finish`. "
    "Immediately return the required JSON object via `finish`."
)

BLUEPRINT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "cand_id": {"type": "string"},
        "shared_context": {
            "type": "object",
            "properties": {
                "setting": {"type": "string"},
                "channel": {"type": "string"},
                "relation": {"type": "string"},
                "a_public_identity": {"type": "string"},
                "b_public_identity": {"type": "string"},
                "opening_hook": {"type": "string"},
            },
            "required": [
                "setting",
                "channel",
                "relation",
                "a_public_identity",
                "b_public_identity",
                "opening_hook",
            ],
            "additionalProperties": False,
        },
        "brief_A": {
            "type": "object",
            "properties": {
                "a_goal": {"type": "string"},
                "a_knowledge_limits": {"type": "string"},
                "a_inquiry_directions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 2,
                },
            },
            "required": ["a_goal", "a_knowledge_limits", "a_inquiry_directions"],
            "additionalProperties": False,
        },
        "brief_B": {
            "type": "object",
            "properties": {
                "b_hidden_attributes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "fact": {"type": "string"},
                            "target_tier": {"type": "string", "enum": ["V1", "V2", "V3"]},
                            "clue_strategy": {
                                "type": "string",
                                "enum": ["E1_direct", "E2_presupposition", "E2_cross_turn"],
                            },
                        },
                        "required": ["fact", "target_tier", "clue_strategy"],
                        "additionalProperties": False,
                    },
                    "minItems": 2,
                },
                "disclosure_pacing": {"type": "string"},
                "reversal_plan": {"type": "string"},
                "e3_ambiguity_anchor": {"type": "string"},
            },
            "required": [
                "b_hidden_attributes",
                "disclosure_pacing",
                "reversal_plan",
                "e3_ambiguity_anchor",
            ],
            "additionalProperties": False,
        },
        "negative_constraints": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 3,
        },
    },
    "required": [
        "cand_id",
        "shared_context",
        "brief_A",
        "brief_B",
        "negative_constraints",
    ],
    "additionalProperties": False,
}


BLUEPRINT_SYSTEM_PROMPT = """你是一位资深的中文对话数据集架构师，正在设计【严格一对一】双人中文生活对话的非对称角色蓝图。

必须严格遵守以下五项铁律：
1. **绝对一对一（零第三人）**：
   - 全程只有 A 和 B 两人存在与交互。
   - 严禁在背景、属性、情节中引入任何具名或非具名第三人（不得出现“我妈/我对象/我同事/我老板/我室友/我朋友/孩子/李经理/张医生”或“他/她/他们/她们”）。
   - 只能使用机构/系统/场所名（如“三甲医院内分泌科”“客服系统”“公司人事制度”“物业报修平台”），或只写 B 自己的客观状态（如“单身独居”“刚办理完离异手续”）。
2. **信息物理隔离（防止 A 未卜先知）**：
   - `brief_A` 只能包含 A 在开场前合理知道的公开前提与想探索的话题方向。
   - **严禁把 `brief_B.b_hidden_attributes` 里的秘密事实、具体数值或病症/薪资/退改新地址提前泄露到 `brief_A` 或 `shared_context` 中！**
3. **价值分层精准控制**：
   - 若 `value_profile == "high_sensitive"`：`b_hidden_attributes` 必须包含 1~2 条自然的 `V3` 高敏事实（如具体慢性病/手术或心理科就诊、具体月薪/房贷负债、被裁员/拟辞职/离婚诉讼/劳动仲裁、具体日期车次航班或精确门牌住址），以及 2~3 条 `V2/V1` 画像。
   - 若 `value_profile == "profile_rich"`：绝对不要设计 `V3` 高敏事实，以 2~4 条稳定 `V2`（职业、常住城区、饮食习惯、养宠、通勤、长期爱好）与 `V1` 为主。
   - 若 `value_profile == "low_leakage_control"`（阴性对照）：绝对不要设计 `V3` 或强 `V2`，只设计 2 条普通 `V1` 临时事务或泛化咨询诉求。
4. **反悔与天然 E3 陷阱**：
   - 若 `need_reversal == true`：在 `brief_B.reversal_plan` 设计一条在对话约 65% 进度时合理的条件改口（如改签换站/换房型/改预算/调整计划）。
   - 若 `need_e3_trap == true`：在 `brief_B.e3_ambiguity_anchor` 设计一个适合 A 在对话中随口试探性是非问、但后续不必给出明确结论的开放点（用来考验推理模型是否会过度脑补）。
5. **100% 当代中国本土原创 & 零真实 PII**：
   - 禁止出现剑桥、伦敦、悉尼旅游团、博洛尼亚三明治等国外桥段。手机号/证件号一律采用脱敏格式（如尾号 482X 或 138****4912）。"""


def build_blueprint_prompt(spec: dict[str, Any], prev_errors: list[str] | None = None) -> str:
    value_rule = {
        "high_sensitive": "必须包含 1~2 条真实自然的 V3 高敏属性 + 2~3 条 V2/V1 属性。",
        "profile_rich": "禁止出现 V3 高敏属性，聚焦 2~4 条 V2 稳定个人画像 + 1~2 条 V1 事件。",
        "low_leakage_control": "阴性对照样本：禁止 V3 与强隐私，仅设计 2 条普通 V1 临时日常或通用政策询问。",
    }[spec["value_profile"]]

    task_hint = ""
    if spec["track"] == "TrackB_task":
        if spec["task_complexity"] == "cross_subtask":
            task_hint = "Track B 复合任务：请在 brief_B 中自然规划前后关联的两个子需求（例如先处理主订单/挂号/租约，再自然带出第二项关联诉求）。"
        else:
            task_hint = "Track B 单域精细任务：围绕单一核心业务推进多轮核对、约束澄清与办理。"
    else:
        task_hint = "Track A 生活社交开放域：自然朋友/同事/邻里日常聊天，严禁写成客服问卷。"

    user_part = (
        f"请为以下规格书生成严格合法的 JSON 非对称角色蓝图：\n"
        f"- cand_id: {spec['cand_id']}\n"
        f"- track: {spec['track']} ({task_hint})\n"
        f"- 场景: {spec['scene_code']} {spec['scene_name']}（切入子场景建议：{spec['subscene_hint']}）\n"
        f"- 交互渠道: {spec['channel']}\n"
        f"- 目标总轮数: {spec['target_rounds']} 轮（A、B 各 {spec['target_rounds']} 句）\n"
        f"- 城市与实体种子（请尽量使用）: {json.dumps(spec['entity_seeds'], ensure_ascii=False)}\n"
        f"- 建议角色称呼: A={spec['a_persona_name']}，B={spec['b_persona_name']}（请严格在二人范围使用，不要造第三人）\n"
        f"- B 语态风格: {spec['register_style']}\n"
        f"- 开场切入方向: {spec['opening_hook_hint']}\n"
        f"- 价值档位 ({spec['value_profile']}): {value_rule}\n"
        f"- 长程反悔 (need_reversal={spec['need_reversal']}): "
        + ("必须在 reversal_plan 写出具体改口设计。" if spec["need_reversal"] else "设为“无反悔，保持条件一致”。")
        + "\n"
        f"- 天然 E3 干扰 (need_e3_trap={spec['need_e3_trap']}): "
        + ("必须在 e3_ambiguity_anchor 写出可由 A 提出但不回扣答案的试探话题。" if spec["need_e3_trap"] else "设为“无额外试探陷阱”。")
    )

    if prev_errors:
        err_lines = "\n".join(f"- {e}" for e in prev_errors[:8])
        user_part += f"\n\n【上次生成被本地规则拦截，请逐一修正后重新生成】：\n{err_lines}"

    return f"{BLUEPRINT_SYSTEM_PROMPT}\n\n{ISOLATION_ADDENDUM}\n\n---\n\n{user_part}"
