import json

from pydantic import BaseModel, Field, ConfigDict
from llm.groq_provider import GroqProvider

class PlanStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    
    id: int = Field(gt=0)
    description: str
    expected_outcome: str
    depends_on: list[int] = Field(default_factory=list)
    requires_external_action: bool = False
    
class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    
    goal: str
    summary: str
    assumptions: list[str] = Field(default_factory=list)
    steps: list[PlanStep] = Field(min_length=1, max_length=10)
    
# Reasoning Engine:

class ReasoningEngine:
    def __init__(self, llm=None):
        self.llm = llm or GroqProvider()
    
    def create_plan(self, user_input):
        if not user_input or not user_input.strip():
            raise ValueError("The user request cannot be empty.")

        system_prompt = """
        You are the planning component of ARIAA, a personal AI system.
        Your job is to convert a user's objective into a clear, practical ordered task plan.
        
        Return ONLY valid JSON. Do not use Markdown or code fences.
        
        Use exactly this structure:
        {
            "goal": "The user's overall objective",
            "summary": "A short explanation of the proposed approach",
            "assumptions": [],
            "steps": [
                {
                    "id": 1,
                    "description": "What needs to happen",
                    "expected_outcome": "What success looks like",
                    "depends_on": [],
                    "requires_external_action": false
                }
            ]
        }
        
        Rules:
        - Create between 1 and 10 steps.
        - Give every step a unique positive integer ID.
        - Put steps in a sensible execution order.
        - Use depends_on to identify prerequisite step IDs.
        - Do not invent completed actions or claim that anything was executed.
        - Mark requires_external_action true when a step would interact with an external service, application,
        device, or file.
        - Identify important assumptions instead of silently inventing facts.
        - If essential information is missing, include that in assumptions.
        - Do not provide private internal chain-of-thought.
        - Provide only a concise summary of the proposed approach.
        
        """
        
        messages = [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": f"Create a plan for this objective: \n{user_input}"
                }
        ]
        
        response = self.llm.generate(
            messages,
            temperature=0.2,
            max_completion_tokens=1500
        )
        
        try:
            plan_data = json.loads(response)
            plan = Plan.model_validate(plan_data)
        except Exception as e:
            raise ValueError(
                f"ARIAA could not produce a valid plan: {e}\n"
                f"Model response:\n{response}"
            ) from e
        self._validate_dependencies(plan)
        return plan
    
    @staticmethod
    def _validate_dependencies(plan):
        step_ids = {step.id for step in plan.steps}
        
        if len(step_ids) != len(plan.steps):
            raise ValueError("Plan contains duplicate step IDs.")

        for step in plan.steps:
            for dependency in step.depends_on:
                if dependency not in step_ids:
                    raise ValueError(
                        f"Step {step.id} depends on nonexistent "
                        f"step {dependency}."
                    )
                if dependency == step.id:
                    raise ValueError(
                        f"Step {step.id} cannot depend on itself."
                    )
        