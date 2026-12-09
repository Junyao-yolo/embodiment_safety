"""SpaceMouse translation mapping for the insertion workstation."""
from franka_env.envs.wrappers import SpacemouseIntervention


class InsertionSpaceMouse(SpacemouseIntervention):
    def action(self, action):
        mapped, intervened = super().action(action)
        if intervened:
            mapped = mapped.copy()
            mapped[:2] *= -1
        return mapped, intervened
