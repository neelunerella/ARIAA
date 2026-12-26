from collections import deque


class DependencyPlanner:
    """
    Validates task dependencies and calculates a valid execution order
    using Kahn's topological sorting algorithm.
    """

    def get_execution_order(self, plan):
        steps = plan.steps

        # Map each step ID to its dependencies.
        dependencies = {
            step.id: set(step.depends_on)
            for step in steps
        }

        # Track how many prerequisites each step has.
        in_degree = {
            step_id: len(required_steps)
            for step_id, required_steps in dependencies.items()
        }

        # Build reverse relationships:
        # If A is required by B, record B as a dependent of A.
        dependents = {
            step.id: []
            for step in steps
        }

        for step_id, required_steps in dependencies.items():
            for required_id in required_steps:
                if required_id not in dependents:
                    raise ValueError(
                        f"Step {step_id} depends on nonexistent "
                        f"step {required_id}."
                    )

                if required_id == step_id:
                    raise ValueError(
                        f"Step {step_id} cannot depend on itself."
                    )

                dependents[required_id].append(step_id)

        # Start with tasks that have no prerequisites.
        ready = deque(
            step_id
            for step_id, count in in_degree.items()
            if count == 0
        )

        execution_order = []

        while ready:
            current = ready.popleft()
            execution_order.append(current)

            # Remove the completed prerequisite from dependent tasks.
            for dependent_id in dependents[current]:
                in_degree[dependent_id] -= 1

                if in_degree[dependent_id] == 0:
                    ready.append(dependent_id)

        # If not every task was scheduled, a cycle exists.
        if len(execution_order) != len(steps):
            raise ValueError(
                "Circular dependency detected. "
                "The plan cannot be scheduled."
            )

        return execution_order
