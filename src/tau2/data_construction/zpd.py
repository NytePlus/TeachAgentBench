"""ZPD-grounded interpretations for five-point knowledge ratings."""

ZPD_KNOWLEDGE_LEVELS: dict[int, dict[str, str]] = {
    1: {
        "zh": "尚未具备必要的前置理解，无法独立处理该知识点；即使给予明确示例、分步提示和持续支架，也很难正确推进。",
        "en": "The prerequisite understanding is not yet established. The student cannot work with this knowledge independently and struggles to make correct progress even with explicit examples, step-by-step prompts, and sustained scaffolding.",
    },
    2: {
        "zh": "处于最近发展区下沿，不能独立完成；在明确示例、细化步骤或持续引导下，可以理解并完成部分环节。",
        "en": "The student is at the lower edge of the zone of proximal development. They cannot complete the work independently, but can understand and perform parts with explicit examples, decomposed steps, or sustained guidance.",
    },
    3: {
        "zh": "处于最近发展区核心，已有部分概念理解并能独立完成熟悉步骤；在针对性提示、追问或纠错支架下，可以完成整体任务。",
        "en": "The student is within the central zone of proximal development. They have partial conceptual understanding and can perform familiar steps independently, but need targeted prompts, probing questions, or corrective scaffolding to complete the full task.",
    },
    4: {
        "zh": "处于最近发展区上沿，大部分内容可以独立完成；只在复杂连接、检查遗漏或迁移到新情境时需要少量提示。",
        "en": "The student is at the upper edge of the zone of proximal development. They can complete most work independently and need only light prompting for complex connections, omission checks, or transfer to a new context.",
    },
    5: {
        "zh": "已达到独立发展水平，无需支架即可正确解释、完成并检查该知识点相关任务，也能迁移到相似情境。",
        "en": "The student has reached independent performance. They can correctly explain, complete, and check tasks involving this knowledge without scaffolding and can transfer it to similar contexts.",
    },
}


def describe_knowledge_scores(
    scores: dict[str, int], language: str
) -> list[dict[str, str | int]]:
    """Expand ratings for audit while keeping model-facing text score-free."""
    return [
        {
            "knowledge_point": name,
            "score": score,
            "zpd_description": ZPD_KNOWLEDGE_LEVELS[score][language],
        }
        for name, score in scores.items()
    ]
