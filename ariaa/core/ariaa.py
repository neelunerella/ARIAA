from intelligence.reasoning import ReasoningEngine
from intelligence.planner import DependencyPlanner

class ARIAA:
    def __init__(self):
        self.reasoning = ReasoningEngine()
        self.plan = None
        
        self.planner = DependencyPlanner()
        self.exection_order = None

    def process_input(self, user_input):
        print("Analyzing...")
        plan = self.reasoning.create_plan(user_input)
        self.plan = plan
        eo = self.planner.get_execution_order(plan)
        self.exection_order = eo
        print("="*50)
        print("ARIAA: PROPOSED PLAN")
        print("="*50)
        
        print(f"Goal: {self.plan.goal}")
        print(f"Approach: {self.plan.summary}")
        
        if plan.assumptions:
            print("Assumptions: ")
            for assumption in plan.assumptions:
                print(f"    _ {assumption}")
        
        print("Steps: ")
        for step in plan.steps:
            print(f"{step.id}. {step.description}")
            print(f"    Expected: {step.expected_outcome}")
            
            if step.depends_on:
                print(f"    Depends on: {step.depends_on}")
            if step.requires_external_action:
                print(f"    Requires external action")
        print("\nRecommended Execution Order:")
        print(" -> ".join(map(str, eo)))
        print("\n" + "="*50)
        return plan