"""
Multi-objective reward engine for the Executive Assistant environment.

Computes composite rewards from task completion, schedule quality,
message responsiveness, efficiency, and personalization alignment.
"""

from typing import Dict, Optional
from env.utils import (
    count_conflicts,
    time_to_minutes,
    time_ranges_overlap,
)


class RewardEngine:
    """Computes multi-objective shaped rewards.

    Reward components:
        1. Task rewards      — completing tasks, weighted by priority.
        2. Schedule rewards   — conflict-free scheduling bonuses/penalties.
        3. Message rewards    — timely replies, especially to urgent messages.
        4. Efficiency rewards — early completion, preference alignment.
        5. Penalties          — missed tasks, ignored urgent messages, invalid actions.
    """

    # Priority weights
    PRIORITY_REWARDS = {"high": 10, "medium": 5, "low": 2}

    def compute(
        self,
        state,
        action_type: str,
        target_id: int,
        result: Dict,
    ) -> float:
        """Compute total reward for the current step.

        Args:
            state: Current State object.
            action_type: The action taken.
            target_id: The target ID acted upon.
            result: Dict with 'success', 'detail', etc. from scheduler.

        Returns:
            Float reward value.
        """
        reward = 0.0

        # Immediate action reward
        reward += self._action_reward(state, action_type, target_id, result)

        # Ongoing state-based rewards
        reward += self._schedule_quality(state)
        reward += self._urgency_penalty(state)

        # Efficiency bonus
        reward += self._efficiency_bonus(state, action_type, result)

        # Preference alignment
        reward += self._preference_reward(state, action_type, target_id)

        # Invalid action penalty
        if not result.get("success", False):
            reward -= 2.0

        return round(reward, 2)

    def _action_reward(
        self,
        state,
        action_type: str,
        target_id: int,
        result: Dict,
    ) -> float:
        """Reward for the specific action taken."""
        if not result.get("success", False):
            return 0.0

        reward = 0.0

        if action_type == "complete_task":
            task = state.get_task_by_id(target_id)
            if task and task["status"] == "completed":
                priority = task.get("priority", "low")
                reward += self.PRIORITY_REWARDS.get(priority, 1)

                # Bonus for completing before deadline
                task_time = time_to_minutes(task["time"])
                current_time = time_to_minutes(state.current_time)
                if current_time <= task_time:
                    reward += 3.0  # On-time bonus

        elif action_type == "schedule_task":
            reward += 1.5  # Proactive scheduling

        elif action_type == "send_reply":
            msg = state.get_message_by_id(target_id)
            if msg:
                if msg.get("urgency") == "high":
                    reward += 5.0  # Urgent reply
                else:
                    reward += 2.0  # Normal reply

        elif action_type == "defer_task":
            task = state.get_task_by_id(target_id)
            if task:
                if task.get("priority") == "low":
                    reward += 0.5  # Reasonable deferral
                elif task.get("priority") == "high":
                    reward -= 3.0  # Bad to defer high-priority

        elif action_type == "reject_task":
            task = state.get_task_by_id(target_id)
            if task:
                if task.get("priority") == "low":
                    reward += 1.0  # Reasonable rejection
                else:
                    reward -= 2.0  # Risky rejection

        elif action_type == "ask_clarification":
            reward += 0.5  # Neutral but acceptable

        return reward

    def _schedule_quality(self, state) -> float:
        """Reward/penalty based on scheduling conflict density."""
        conflicts = count_conflicts(state.tasks)
        if conflicts == 0:
            return 2.0  # Conflict-free bonus
        else:
            return -2.0 * conflicts  # Penalty per conflict

    def _urgency_penalty(self, state) -> float:
        """Penalty for unaddressed urgent items."""
        penalty = 0.0

        # Missed tasks
        for t in state.tasks:
            if t["status"] == "missed":
                priority = t.get("priority", "low")
                penalty -= self.PRIORITY_REWARDS.get(priority, 1) * 0.5

        # Unhandled urgent messages (accumulating pressure)
        urgent_unreplied = sum(
            1 for m in state.inbox
            if m.get("urgency") == "high" and not m.get("replied", False)
        )
        penalty -= urgent_unreplied * 1.5

        return penalty

    def _efficiency_bonus(
        self,
        state,
        action_type: str,
        result: Dict,
    ) -> float:
        """Bonus for efficient time usage."""
        if not result.get("success", False):
            return 0.0

        bonus = 0.0

        # Reward for acting early in the day (proactive behavior)
        current_mins = time_to_minutes(state.current_time)
        if current_mins < time_to_minutes("10:00"):
            bonus += 0.5  # Morning productivity bonus
        elif current_mins > time_to_minutes("16:00"):
            bonus -= 0.3  # Slight penalty for late-day scrambling

        return bonus

    def _preference_reward(
        self,
        state,
        action_type: str,
        target_id: int,
    ) -> float:
        """Reward for aligning with user preferences."""
        prefs = state.preferences
        if not prefs:
            return 0.0

        reward = 0.0

        if action_type == "schedule_task":
            task = state.get_task_by_id(target_id)
            if task:
                # Bonus for scheduling in preferred times
                preferred_times = prefs.get("preferred_meeting_times", [])
                if task["time"] in preferred_times:
                    reward += 1.0

                # Penalty for scheduling during focus hours
                focus_hours = prefs.get("focus_hours", [])
                if task["time"] in focus_hours and task.get("type") == "meeting":
                    reward -= 2.0

        return reward

    def compute_episode_summary(self, state) -> Dict:
        """Compute a summary of reward components for the full episode."""
        tasks = state.tasks
        inbox = state.inbox

        completed_reward = sum(
            self.PRIORITY_REWARDS.get(t["priority"], 1)
            for t in tasks if t["status"] == "completed"
        )
        missed_penalty = sum(
            -self.PRIORITY_REWARDS.get(t["priority"], 1) * 0.5
            for t in tasks if t["status"] == "missed"
        )
        conflicts = count_conflicts(tasks)
        replied = sum(1 for m in inbox if m.get("replied", False))
        urgent_unreplied = sum(
            1 for m in inbox
            if m.get("urgency") == "high" and not m.get("replied", False)
        )

        return {
            "completed_reward": completed_reward,
            "missed_penalty": missed_penalty,
            "conflict_count": conflicts,
            "messages_replied": replied,
            "urgent_unreplied": urgent_unreplied,
        }
