"""Interpretations for the three ranges distinguished by ZPD theory."""

ZPD_KNOWLEDGE_LEVELS: dict[int, dict[str, str]] = {
    1: {
        "zh": "超出当前发展能力范围：尚未具备必要的前置理解，无法独立处理该知识点；即使给予明确示例、分步提示和持续支架，也很难正确推进。",
        "en": "Beyond the student's current developmental reach: the prerequisite understanding is not yet established. The student cannot work with this knowledge independently and struggles to make correct progress even with explicit examples, step-by-step prompts, and sustained scaffolding.",
    },
    2: {
        "zh": "处于最近发展区：尚不能独立完成，但在成人或更有能力同伴提供适当示例、提示、追问或分步支架时，可以理解并完成。",
        "en": "Within the zone of proximal development: the student cannot yet complete the work independently, but can understand and complete it with appropriate examples, prompts, probing questions, or step-by-step scaffolding from an adult or more capable peer.",
    },
    3: {
        "zh": "处于实际发展水平：无需他人支架即可独立、正确地解释、完成并检查该知识点相关任务，也能迁移到相似情境。",
        "en": "Within the student's actual developmental level: they can independently and correctly explain, complete, and check tasks involving this knowledge without external scaffolding and can transfer it to similar contexts.",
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
