from typing import Dict, List

from fusionaqa.feedback.llm_client import llm_polish_feedback


def _template_feedback(structured: Dict) -> str:
    score = structured["predictions"]["score"]
    coarse = structured["predictions"]["coarse_bin"]
    violations: List[Dict] = structured["rule_analysis"]["violations"]

    lines = []
    lines.append(f"总评：动作质量分数为 {score:.3f}（质量档位 {coarse}）。")
    if not violations:
        lines.append("主要问题：未发现明显违规模式，动作整体较稳定。")
        lines.append("改进建议：保持节奏一致，逐步提高动作幅度和控制力。")
        return "\n".join(lines)

    lines.append("主要问题：")
    for v in violations[:3]:
        lines.append(f"- {v['type']}：{v['evidence']}")
    lines.append("改进建议：")
    for v in violations[:3]:
        lines.append(f"- {v['advice']}")
    return "\n".join(lines)


def compose_feedback(structured: Dict, use_llm: bool = False) -> str:
    if use_llm:
        llm_text = llm_polish_feedback(structured)
        if llm_text:
            return llm_text
    return _template_feedback(structured)

