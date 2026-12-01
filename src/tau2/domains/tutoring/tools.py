"""Tool-free tutoring toolkit that retains the task's environment state."""

from tau2.environment.toolkit import ToolKitBase


class TutoringTools(ToolKitBase):
    """Expose no agent tools during situated tutoring or pedagogical judgment."""
