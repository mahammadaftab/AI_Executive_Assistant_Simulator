!pip install gradio plotly

import json, copy, random, math, numpy as np, plotly.graph_objects as go, gradio as gr

# ==== Source: env\utils.py ====
"""
Utility functions for time parsing, conflict detection, and metrics computation.
"""

from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional


# â”€â”€â”€ Time Utilities â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

TIME_SLOTS = [
    "08:00", "08:30", "09:00", "09:30", "10:00", "10:30",
    "11:00", "11:30", "12:00", "12:30", "13:00", "13:30",
    "14:00", "14:30", "15:00", "15:30", "16:00", "16:30",
    "17:00", "17:30", "18:00"
]

DURATIONS = [30, 60, 90, 120]  # minutes


def parse_time(time_str: str) -> datetime:
    """Parse a HH:MM time string into a datetime object (date fixed to today)."""
    return datetime.strptime(time_str, "%H:%M")


def time_to_minutes(time_str: str) -> int:
    """Convert HH:MM to total minutes since midnight."""
    dt = parse_time(time_str)
    return dt.hour * 60 + dt.minute


def minutes_to_time(minutes: int) -> str:
    """Convert total minutes since midnight to HH:MM string."""
    h = minutes // 60
    m = minutes % 60
    return f"{h:02d}:{m:02d}"


def get_end_time(start_time: str, duration_minutes: int) -> str:
    """Calculate end time given start time and duration in minutes."""
    start_mins = time_to_minutes(start_time)
    end_mins = start_mins + duration_minutes
    return minutes_to_time(end_mins)


def time_ranges_overlap(
    start1: str, dur1: int, start2: str, dur2: int
) -> bool:
    """Check if two time ranges overlap.

    Args:
        start1: Start time of first range (HH:MM).
        dur1: Duration of first range in minutes.
        start2: Start time of second range (HH:MM).
        dur2: Duration of second range in minutes.

    Returns:
        True if the ranges overlap.
    """
    s1 = time_to_minutes(start1)
    e1 = s1 + dur1
    s2 = time_to_minutes(start2)
    e2 = s2 + dur2
    return s1 < e2 and s2 < e1


def advance_time_slot(current_time: str, steps: int = 1) -> str:
    """Advance to the next time slot(s)."""
    current_mins = time_to_minutes(current_time)
    new_mins = current_mins + (30 * steps)
    # Clamp to end of day
    new_mins = min(new_mins, time_to_minutes("18:00"))
    return minutes_to_time(new_mins)


# â”€â”€â”€ Conflict Detection â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def build_conflict_graph(tasks: List[Dict]) -> Dict[int, List[int]]:
    """Build an adjacency list of task conflicts based on time overlaps.

    Args:
        tasks: List of task dicts with 'id', 'time', 'duration', 'status'.

    Returns:
        Dict mapping task_id â†’ list of conflicting task_ids.
    """
    scheduled = [
        t for t in tasks
        if t["status"] in ("pending", "scheduled", "completed")
    ]
    conflicts: Dict[int, List[int]] = {t["id"]: [] for t in scheduled}

    for i, t1 in enumerate(scheduled):
        for t2 in scheduled[i + 1:]:
            if time_ranges_overlap(
                t1["time"], t1.get("duration", 30),
                t2["time"], t2.get("duration", 30)
            ):
                conflicts[t1["id"]].append(t2["id"])
                conflicts[t2["id"]].append(t1["id"])

    return conflicts


def count_conflicts(tasks: List[Dict]) -> int:
    """Count the total number of unique conflict pairs."""
    graph = build_conflict_graph(tasks)
    count = 0
    seen = set()
    for tid, neighbors in graph.items():
        for nid in neighbors:
            pair = (min(tid, nid), max(tid, nid))
            if pair not in seen:
                seen.add(pair)
                count += 1
    return count


# â”€â”€â”€ Metrics Computation â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def compute_metrics(state_dict: Dict) -> Dict[str, float]:
    """Compute evaluation metrics from a terminal state.

    Metrics:
        - task_completion_rate: fraction of tasks completed.
        - high_priority_completion: fraction of high-priority tasks completed.
        - conflict_count: number of scheduling conflicts remaining.
        - message_response_rate: fraction of inbox messages replied to.
        - efficiency_score: weighted composite score (0â€“100).
    """
    tasks = state_dict.get("tasks", [])
    inbox = state_dict.get("inbox", [])

    # Task completion
    total_tasks = len(tasks) if tasks else 1
    completed = sum(1 for t in tasks if t["status"] == "completed")
    task_completion_rate = completed / total_tasks

    # High-priority completion
    high_tasks = [t for t in tasks if t["priority"] == "high"]
    high_completed = sum(1 for t in high_tasks if t["status"] == "completed")
    high_priority_completion = (
        high_completed / len(high_tasks) if high_tasks else 1.0
    )

    # Conflicts
    conflict_count = count_conflicts(tasks)

    # Message response
    total_messages = len(inbox) if inbox else 1
    replied = sum(1 for m in inbox if m.get("replied", False))
    message_response_rate = replied / total_messages

    # Efficiency score (weighted composite)
    efficiency_score = (
        task_completion_rate * 35
        + high_priority_completion * 30
        + message_response_rate * 20
        + max(0, (1 - conflict_count / max(total_tasks, 1))) * 15
    )

    return {
        "task_completion_rate": round(task_completion_rate, 3),
        "high_priority_completion": round(high_priority_completion, 3),
        "conflict_count": conflict_count,
        "message_response_rate": round(message_response_rate, 3),
        "efficiency_score": round(efficiency_score, 1),
    }


# â”€â”€â”€ Task/Message Titles â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

MEETING_TITLES = [
    "Q4 Strategy Review", "1:1 with Manager", "Sprint Planning",
    "Client Call â€” Acme Corp", "Board Presentation Prep",
    "Design Review", "Weekly Standup", "Investor Update",
    "Product Roadmap Sync", "Cross-team Alignment",
    "Budget Review Meeting", "Hiring Panel Interview",
    "Vendor Negotiation", "Architecture Review",
    "Marketing Campaign Kickoff"
]

WORK_TITLES = [
    "Finalize Q3 Report", "Review PR #247", "Update Documentation",
    "Prepare Slide Deck", "Analyze Sales Data",
    "Write Technical Spec", "Code Review Session",
    "Database Migration Plan", "Security Audit Follow-up",
    "Performance Optimization", "Deploy Hotfix v2.3.1",
    "Update CI/CD Pipeline", "Refactor Auth Module",
    "Write Unit Tests", "API Integration Testing"
]

PERSONAL_TITLES = [
    "Dentist Appointment", "Gym Session", "Lunch with Friend",
    "Pick Up Dry Cleaning", "Car Service Appointment",
    "Call Insurance Company", "Grocery Shopping",
    "Yoga Class", "Parent-Teacher Conference",
    "Home Repair â€” Plumber"
]

MESSAGE_CONTENTS_URGENT = [
    "Need the quarterly figures ASAP for the board meeting.",
    "Critical bug in production â€” customer-facing. Please advise.",
    "Client escalation: contract renewal at risk. Call me.",
    "Server outage alert: all hands on deck.",
    "Investor meeting moved to tomorrow. Need deck by EOD.",
    "Legal flagged compliance issue. Immediate review needed.",
    "VP requesting project status update within the hour.",
]

MESSAGE_CONTENTS_NORMAL = [
    "FYI: Updated the shared drive with new templates.",
    "Team lunch this Friday â€” please RSVP.",
    "Quick question about the API changes in v2.4.",
    "Sharing meeting notes from yesterday's sync.",
    "Reminder: timesheets due by Friday.",
    "New onboarding docs are ready for review.",
    "Coffee chat next week? Let me know your availability.",
]

SENDERS = [
    "CEO", "VP Engineering", "Product Manager", "HR Director",
    "CFO", "Team Lead", "Client â€” Acme Corp", "External Counsel",
    "Marketing Director", "CTO", "Board Member",
    "Direct Report â€” Alex", "Direct Report â€” Priya",
    "Colleague â€” Jordan", "Colleague â€” Sam"
]


# ==== Source: env\state.py ====
"""
State representation for the Executive Assistant environment.

Supports partial observability through hidden tasks and delayed inbox
messages that are progressively revealed as time advances.
"""

from copy import deepcopy
from typing import List, Dict, Optional




class State:
    """Environment state holding tasks, inbox, preferences, and hidden elements.

    Attributes:
        current_time: Current simulation time (HH:MM).
        tasks: List of visible task dicts.
        inbox: List of visible inbox message dicts.
        preferences: User preference profile for personalization.
        hidden_tasks: Tasks not yet revealed (partial observability).
        delayed_inbox: Messages arriving later (partial observability).
        action_log: History of actions taken by the agent.
    """

    def __init__(
        self,
        current_time: str,
        tasks: List[Dict],
        inbox: List[Dict],
        preferences: Optional[Dict] = None,
        hidden_tasks: Optional[List[Dict]] = None,
        delayed_inbox: Optional[List[Dict]] = None,
    ):
        self.current_time = current_time
        self.tasks = tasks
        self.inbox = inbox
        self.preferences = preferences or {
            "preferred_meeting_times": ["09:00", "10:00", "14:00"],
            "focus_hours": ["11:00", "11:30"],
            "priority_weight": {"high": 3, "medium": 2, "low": 1},
            "max_meetings_per_day": 5,
            "preferred_break_after": 2,  # meetings before needing a break
        }
        self.hidden_tasks = hidden_tasks or []
        self.delayed_inbox = delayed_inbox or []
        self.action_log: List[Dict] = []

    def advance_time(self, new_time: str) -> Dict[str, list]:
        """Advance the clock and reveal any hidden tasks / delayed messages.

        Items are revealed when their 'reveal_at' time <= new_time.

        Returns:
            Dict with 'new_tasks' and 'new_messages' lists of revealed items.
        """
        self.current_time = new_time
        current_mins = time_to_minutes(new_time)

        revealed_tasks = []
        remaining_hidden = []
        for task in self.hidden_tasks:
            reveal_mins = time_to_minutes(task.get("reveal_at", "08:00"))
            if reveal_mins <= current_mins:
                # Remove reveal metadata before adding to visible tasks
                clean_task = {k: v for k, v in task.items() if k != "reveal_at"}
                self.tasks.append(clean_task)
                revealed_tasks.append(clean_task)
            else:
                remaining_hidden.append(task)
        self.hidden_tasks = remaining_hidden

        revealed_messages = []
        remaining_delayed = []
        for msg in self.delayed_inbox:
            reveal_mins = time_to_minutes(msg.get("reveal_at", "08:00"))
            if reveal_mins <= current_mins:
                clean_msg = {k: v for k, v in msg.items() if k != "reveal_at"}
                self.inbox.append(clean_msg)
                revealed_messages.append(clean_msg)
            else:
                remaining_delayed.append(msg)
        self.delayed_inbox = remaining_delayed

        # Mark tasks as missed if their time has passed and they're still pending
        for task in self.tasks:
            task_mins = time_to_minutes(task["time"])
            task_end = task_mins + task.get("duration", 30)
            if task["status"] == "pending" and current_mins > task_end:
                task["status"] = "missed"

        return {"new_tasks": revealed_tasks, "new_messages": revealed_messages}

    def is_terminal(self) -> bool:
        """Check if the episode is complete.

        Terminal when all visible tasks are resolved (not pending)
        AND no more hidden tasks/messages remain.
        """
        all_resolved = all(
            t["status"] != "pending" for t in self.tasks
        )
        no_hidden = len(self.hidden_tasks) == 0 and len(self.delayed_inbox) == 0
        return all_resolved and no_hidden

    def get_pending_tasks(self) -> List[Dict]:
        """Get all tasks still in 'pending' status."""
        return [t for t in self.tasks if t["status"] == "pending"]

    def get_unreplied_messages(self) -> List[Dict]:
        """Get all inbox messages not yet replied to."""
        return [m for m in self.inbox if not m.get("replied", False)]

    def get_task_by_id(self, task_id: int) -> Optional[Dict]:
        """Find a task by its ID."""
        for t in self.tasks:
            if t["id"] == task_id:
                return t
        return None

    def get_message_by_id(self, msg_id: int) -> Optional[Dict]:
        """Find an inbox message by its ID."""
        for m in self.inbox:
            if m["id"] == msg_id:
                return m
        return None

    def log_action(self, action_type: str, target_id: int, result: str):
        """Record an action in the action log."""
        self.action_log.append({
            "time": self.current_time,
            "action": action_type,
            "target_id": target_id,
            "result": result,
        })

    def to_dict(self) -> Dict:
        """Serialize visible state to a dictionary (observation).

        Note: Hidden tasks and delayed inbox are NOT included â€”
        this enforces partial observability.
        """
        return {
            "time": self.current_time,
            "tasks": deepcopy(self.tasks),
            "inbox": deepcopy(self.inbox),
            "preferences": deepcopy(self.preferences),
        }

    def full_dict(self) -> Dict:
        """Serialize FULL state including hidden elements (for debugging)."""
        d = self.to_dict()
        d["hidden_tasks"] = deepcopy(self.hidden_tasks)
        d["delayed_inbox"] = deepcopy(self.delayed_inbox)
        d["action_log"] = deepcopy(self.action_log)
        return d

    def __repr__(self) -> str:
        return (
            f"State(time={self.current_time}, "
            f"tasks={len(self.tasks)}, inbox={len(self.inbox)}, "
            f"hidden={len(self.hidden_tasks)}, delayed={len(self.delayed_inbox)})"
        )


# ==== Source: env\actions.py ====
"""
Action definitions and action masking for the Executive Assistant environment.

Provides the action vocabulary, parsing, and validity checking to prevent
agents from taking illegal actions.
"""

from typing import List, Dict, Tuple, Optional


# â”€â”€â”€ Action Vocabulary â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

ACTIONS = [
    "schedule_task",     # 0: Schedule a pending task into a time slot
    "complete_task",     # 1: Mark a scheduled/pending task as completed
    "defer_task",        # 2: Defer a task to a later time
    "send_reply",        # 3: Reply to an inbox message
    "reject_task",       # 4: Reject / cancel a task
    "ask_clarification", # 5: Ask for clarification on a task or message
]

ACTION_TO_IDX = {a: i for i, a in enumerate(ACTIONS)}
IDX_TO_ACTION = {i: a for i, a in enumerate(ACTIONS)}


# â”€â”€â”€ Action Parsing â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def parse_action(action_input) -> Tuple[str, int]:
    """Parse various action input formats into (action_type, target_id).

    Supports:
        - Tuple/list: ("complete_task", 3)
        - Dict: {"action": "complete_task", "target": 3}
        - String: "complete_task"  (target defaults to 0)
        - Int: 1  (maps to action index, target defaults to 0)

    Returns:
        (action_type_str, target_id)
    """
    if isinstance(action_input, (tuple, list)):
        action_type = str(action_input[0])
        target_id = int(action_input[1]) if len(action_input) > 1 else 0
    elif isinstance(action_input, dict):
        action_type = action_input.get("action", "defer_task")
        target_id = int(action_input.get("target", 0))
    elif isinstance(action_input, int):
        action_type = IDX_TO_ACTION.get(action_input, "defer_task")
        target_id = 0
    elif isinstance(action_input, str):
        action_type = action_input
        target_id = 0
    else:
        action_type = "defer_task"
        target_id = 0

    # Validate action type
    if action_type not in ACTIONS:
        action_type = "defer_task"

    return action_type, target_id


# â”€â”€â”€ Action Masking â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def get_valid_actions(state_dict: Dict) -> List[Tuple[str, int]]:
    """Return all legal (action_type, target_id) pairs for the current state.

    Action masking rules:
        - schedule_task: only for pending tasks
        - complete_task: only for pending or scheduled tasks
        - defer_task: only for pending tasks
        - send_reply: only for unreplied messages
        - reject_task: only for pending tasks
        - ask_clarification: for any pending task or unreplied message
    """
    valid = []
    tasks = state_dict.get("tasks", [])
    inbox = state_dict.get("inbox", [])

    pending_tasks = [t for t in tasks if t["status"] == "pending"]
    scheduled_tasks = [t for t in tasks if t["status"] == "scheduled"]
    unreplied_msgs = [m for m in inbox if not m.get("replied", False)]

    # schedule_task â€” pending tasks only
    for t in pending_tasks:
        valid.append(("schedule_task", t["id"]))

    # complete_task â€” pending or scheduled tasks
    for t in pending_tasks + scheduled_tasks:
        valid.append(("complete_task", t["id"]))

    # defer_task â€” pending tasks only
    for t in pending_tasks:
        valid.append(("defer_task", t["id"]))

    # send_reply â€” unreplied messages only
    for m in unreplied_msgs:
        valid.append(("send_reply", m["id"]))

    # reject_task â€” pending tasks only
    for t in pending_tasks:
        valid.append(("reject_task", t["id"]))

    # ask_clarification â€” pending tasks or unreplied messages
    for t in pending_tasks:
        valid.append(("ask_clarification", t["id"]))
    for m in unreplied_msgs:
        valid.append(("ask_clarification", m["id"]))

    # If no valid actions exist, allow a no-op defer
    if not valid:
        valid.append(("defer_task", 0))

    return valid


def is_valid_action(
    action_type: str, target_id: int, state_dict: Dict
) -> bool:
    """Check if a specific action is valid in the current state."""
    valid = get_valid_actions(state_dict)
    return (action_type, target_id) in valid


def get_action_mask(state_dict: Dict) -> List[int]:
    """Get a binary mask over the action space.

    Returns a list of 0s and 1s for each action index,
    where 1 means at least one valid target exists for that action type.
    """
    valid = get_valid_actions(state_dict)
    valid_types = set(a[0] for a in valid)
    return [1 if action in valid_types else 0 for action in ACTIONS]


# ==== Source: env\scheduler.py ====
"""
Scheduler with temporal reasoning engine.

Handles action execution, time-slot management, overlap detection,
and conflict graph construction.
"""

from typing import Dict, Optional, List

    time_to_minutes,
    minutes_to_time,
    time_ranges_overlap,
    advance_time_slot,
    build_conflict_graph,
    TIME_SLOTS,
)


class Scheduler:
    """Applies agent actions to the environment state.

    Features:
        - Temporal reasoning with duration-aware scheduling.
        - Conflict detection via overlap checks.
        - Conflict graph construction for analysis.
        - Automatic time advancement.
    """

    def apply_action(self, state, action_type: str, target_id: int) -> Dict:
        """Apply an action to the state and return a result dict.

        Args:
            state: The current State object (mutated in place).
            action_type: One of the defined actions.
            target_id: ID of the task or message to act on.

        Returns:
            Dict with keys:
                - success (bool): Whether the action was executed.
                - detail (str): Description of what happened.
                - conflicts_created (int): New conflicts introduced (if any).
        """
        result = {"success": False, "detail": "", "conflicts_created": 0}

        if action_type == "schedule_task":
            result = self._schedule_task(state, target_id)

        elif action_type == "complete_task":
            result = self._complete_task(state, target_id)

        elif action_type == "defer_task":
            result = self._defer_task(state, target_id)

        elif action_type == "send_reply":
            result = self._send_reply(state, target_id)

        elif action_type == "reject_task":
            result = self._reject_task(state, target_id)

        elif action_type == "ask_clarification":
            result = self._ask_clarification(state, target_id)

        else:
            result["detail"] = f"Unknown action: {action_type}"

        # Log the action
        state.log_action(
            action_type, target_id,
            "success" if result["success"] else "failed"
        )

        # Advance time by one slot after each action
        new_time = advance_time_slot(state.current_time, steps=1)
        revealed = state.advance_time(new_time)

        # Add reveal info to result
        result["revealed_tasks"] = len(revealed.get("new_tasks", []))
        result["revealed_messages"] = len(revealed.get("new_messages", []))

        return result

    def _schedule_task(self, state, task_id: int) -> Dict:
        """Schedule a pending task â€” find a suitable time slot."""
        task = state.get_task_by_id(task_id)
        if not task:
            return {"success": False, "detail": f"Task {task_id} not found.", "conflicts_created": 0}
        if task["status"] != "pending":
            return {"success": False, "detail": f"Task {task_id} is not pending.", "conflicts_created": 0}

        # Find the best available slot
        duration = task.get("duration", 30)
        best_slot = self._find_best_slot(state, task, duration)

        if best_slot:
            old_conflicts = self._count_current_conflicts(state)
            task["time"] = best_slot
            task["status"] = "scheduled"
            new_conflicts = self._count_current_conflicts(state)
            conflicts_created = max(0, new_conflicts - old_conflicts)

            return {
                "success": True,
                "detail": f"Task {task_id} scheduled at {best_slot} ({duration}min).",
                "conflicts_created": conflicts_created,
            }
        else:
            # Schedule at current time even if it conflicts (agent should learn)
            task["status"] = "scheduled"
            return {
                "success": True,
                "detail": f"Task {task_id} scheduled at {task['time']} (no ideal slot).",
                "conflicts_created": 0,
            }

    def _complete_task(self, state, task_id: int) -> Dict:
        """Mark a task as completed."""
        task = state.get_task_by_id(task_id)
        if not task:
            return {"success": False, "detail": f"Task {task_id} not found.", "conflicts_created": 0}
        if task["status"] not in ("pending", "scheduled"):
            return {
                "success": False,
                "detail": f"Task {task_id} cannot be completed (status: {task['status']}).",
                "conflicts_created": 0,
            }

        task["status"] = "completed"
        task["completed_at"] = state.current_time
        return {
            "success": True,
            "detail": f"Task {task_id} completed at {state.current_time}.",
            "conflicts_created": 0,
        }

    def _defer_task(self, state, task_id: int) -> Dict:
        """Defer a task to a later time slot."""
        task = state.get_task_by_id(task_id)
        if not task:
            return {"success": False, "detail": f"Task {task_id} not found.", "conflicts_created": 0}
        if task["status"] != "pending":
            return {
                "success": False,
                "detail": f"Task {task_id} cannot be deferred (status: {task['status']}).",
                "conflicts_created": 0,
            }

        # Move task to a later time
        current_mins = time_to_minutes(task["time"])
        new_mins = current_mins + 60  # Defer by 1 hour
        max_mins = time_to_minutes("17:30")

        if new_mins <= max_mins:
            task["time"] = minutes_to_time(new_mins)
            task["status"] = "pending"  # Still pending, just deferred
            return {
                "success": True,
                "detail": f"Task {task_id} deferred to {task['time']}.",
                "conflicts_created": 0,
            }
        else:
            task["status"] = "deferred"
            return {
                "success": True,
                "detail": f"Task {task_id} deferred out of today.",
                "conflicts_created": 0,
            }

    def _send_reply(self, state, msg_id: int) -> Dict:
        """Reply to an inbox message."""
        msg = state.get_message_by_id(msg_id)
        if not msg:
            return {"success": False, "detail": f"Message {msg_id} not found.", "conflicts_created": 0}
        if msg.get("replied", False):
            return {
                "success": False,
                "detail": f"Message {msg_id} already replied.",
                "conflicts_created": 0,
            }

        msg["replied"] = True
        msg["replied_at"] = state.current_time
        return {
            "success": True,
            "detail": f"Replied to message {msg_id} from {msg.get('sender', 'unknown')}.",
            "conflicts_created": 0,
        }

    def _reject_task(self, state, task_id: int) -> Dict:
        """Reject/cancel a task."""
        task = state.get_task_by_id(task_id)
        if not task:
            return {"success": False, "detail": f"Task {task_id} not found.", "conflicts_created": 0}
        if task["status"] != "pending":
            return {
                "success": False,
                "detail": f"Task {task_id} cannot be rejected (status: {task['status']}).",
                "conflicts_created": 0,
            }

        task["status"] = "rejected"
        return {
            "success": True,
            "detail": f"Task {task_id} rejected.",
            "conflicts_created": 0,
        }

    def _ask_clarification(self, state, target_id: int) -> Dict:
        """Ask for clarification about a task or message."""
        task = state.get_task_by_id(target_id)
        msg = state.get_message_by_id(target_id)

        if task and task["status"] == "pending":
            return {
                "success": True,
                "detail": f"Asked clarification for task {target_id}.",
                "conflicts_created": 0,
            }
        elif msg and not msg.get("replied", False):
            return {
                "success": True,
                "detail": f"Asked clarification for message {target_id}.",
                "conflicts_created": 0,
            }
        else:
            return {
                "success": False,
                "detail": f"No valid target {target_id} for clarification.",
                "conflicts_created": 0,
            }

    def _find_best_slot(self, state, task: Dict, duration: int) -> Optional[str]:
        """Find the best available time slot for a task.

        Considers:
            1. No overlap with existing scheduled tasks.
            2. Preferring the task's original time.
            3. Preferring user-preferred times.
            4. Earliest available slot otherwise.
        """
        existing = [
            t for t in state.tasks
            if t["id"] != task["id"]
            and t["status"] in ("scheduled", "pending", "completed")
        ]

        def has_overlap(slot: str) -> bool:
            for t in existing:
                if time_ranges_overlap(
                    slot, duration,
                    t["time"], t.get("duration", 30)
                ):
                    return True
            return False

        # Try original time first
        if not has_overlap(task["time"]):
            return task["time"]

        # Try preferred times
        preferred = state.preferences.get("preferred_meeting_times", [])
        for slot in preferred:
            if not has_overlap(slot) and time_to_minutes(slot) >= time_to_minutes(state.current_time):
                return slot

        # Try all available slots from current time onwards
        for slot in TIME_SLOTS:
            if time_to_minutes(slot) >= time_to_minutes(state.current_time):
                if not has_overlap(slot):
                    return slot

        return None  # No slot found

    def _count_current_conflicts(self, state) -> int:
        """Count current scheduling conflicts."""
        from env.utils import count_conflicts
        return count_conflicts(state.tasks)

    def get_conflict_graph(self, state) -> Dict[int, list]:
        """Build and return the task conflict graph."""
        return build_conflict_graph(state.tasks)

    def get_schedule_summary(self, state) -> List[Dict]:
        """Get a sorted schedule summary for visualization."""
        scheduled = [
            {
                "id": t["id"],
                "title": t["title"],
                "time": t["time"],
                "duration": t.get("duration", 30),
                "priority": t["priority"],
                "status": t["status"],
                "type": t.get("type", "work"),
            }
            for t in state.tasks
            if t["status"] in ("scheduled", "completed", "pending")
        ]
        return sorted(scheduled, key=lambda x: time_to_minutes(x["time"]))


# ==== Source: env\rewards.py ====
"""
Multi-objective reward engine for the Executive Assistant environment.

Computes composite rewards from task completion, schedule quality,
message responsiveness, efficiency, and personalization alignment.
"""

from typing import Dict, Optional

    count_conflicts,
    time_to_minutes,
    time_ranges_overlap,
)


class RewardEngine:
    """Computes multi-objective shaped rewards.

    Reward components:
        1. Task rewards      â€” completing tasks, weighted by priority.
        2. Schedule rewards   â€” conflict-free scheduling bonuses/penalties.
        3. Message rewards    â€” timely replies, especially to urgent messages.
        4. Efficiency rewards â€” early completion, preference alignment.
        5. Penalties          â€” missed tasks, ignored urgent messages, invalid actions.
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


# ==== Source: env\scenario_generator.py ====
"""
Curriculum-aware scenario generator.

Produces randomized but structured scenarios with configurable difficulty:
    - Easy:   3â€“5 tasks, few conflicts, no hidden items.
    - Medium: 5â€“8 tasks, some conflicts, some hidden items.
    - Hard:   8â€“12 tasks, many conflicts, many hidden items.
"""

import random
from typing import Optional



    TIME_SLOTS,
    DURATIONS,
    MEETING_TITLES,
    WORK_TITLES,
    PERSONAL_TITLES,
    MESSAGE_CONTENTS_URGENT,
    MESSAGE_CONTENTS_NORMAL,
    SENDERS,
)


# â”€â”€â”€ Difficulty Profiles â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

DIFFICULTY_PROFILES = {
    "easy": {
        "task_range": (3, 5),
        "inbox_range": (2, 3),
        "conflict_probability": 0.1,
        "hidden_ratio": 0.0,
        "delayed_ratio": 0.0,
        "high_priority_ratio": 0.2,
        "urgent_message_ratio": 0.2,
        "duration_choices": [30],
    },
    "medium": {
        "task_range": (5, 8),
        "inbox_range": (3, 5),
        "conflict_probability": 0.3,
        "hidden_ratio": 0.2,
        "delayed_ratio": 0.2,
        "high_priority_ratio": 0.3,
        "urgent_message_ratio": 0.3,
        "duration_choices": [30, 60],
    },
    "hard": {
        "task_range": (8, 12),
        "inbox_range": (5, 8),
        "conflict_probability": 0.5,
        "hidden_ratio": 0.3,
        "delayed_ratio": 0.3,
        "high_priority_ratio": 0.4,
        "urgent_message_ratio": 0.4,
        "duration_choices": [30, 60, 90, 120],
    },
}


class ScenarioGenerator:
    """Generates diverse, curriculum-aware simulation scenarios."""

    def __init__(self, difficulty: str = "medium", seed: Optional[int] = None):
        """Initialize the generator.

        Args:
            difficulty: One of 'easy', 'medium', 'hard'.
            seed: Optional random seed for reproducibility.
        """
        self.difficulty = difficulty
        self.profile = DIFFICULTY_PROFILES.get(difficulty, DIFFICULTY_PROFILES["medium"])
        if seed is not None:
            random.seed(seed)

    def set_difficulty(self, difficulty: str):
        """Update the difficulty level (for curriculum learning)."""
        self.difficulty = difficulty
        self.profile = DIFFICULTY_PROFILES.get(difficulty, DIFFICULTY_PROFILES["medium"])

    def generate(self) -> State:
        """Generate a complete scenario with tasks, inbox, and optional hidden elements.

        Returns:
            A new State object.
        """
        profile = self.profile

        # Generate visible tasks
        num_tasks = random.randint(*profile["task_range"])
        all_tasks = self._generate_tasks(num_tasks, profile)

        # Split into visible and hidden
        hidden_count = int(len(all_tasks) * profile["hidden_ratio"])
        random.shuffle(all_tasks)
        visible_tasks = all_tasks[hidden_count:]
        hidden_tasks = all_tasks[:hidden_count]

        # Set reveal times for hidden tasks
        for ht in hidden_tasks:
            reveal_slot = random.choice(TIME_SLOTS[2:8])  # Reveal between 09:00â€“11:30
            ht["reveal_at"] = reveal_slot

        # Generate inbox messages
        num_messages = random.randint(*profile["inbox_range"])
        all_messages = self._generate_messages(num_messages, profile)

        # Split into immediate and delayed
        delayed_count = int(len(all_messages) * profile["delayed_ratio"])
        random.shuffle(all_messages)
        visible_messages = all_messages[delayed_count:]
        delayed_messages = all_messages[:delayed_count]

        # Set reveal times for delayed messages
        for dm in delayed_messages:
            reveal_slot = random.choice(TIME_SLOTS[2:10])
            dm["reveal_at"] = reveal_slot

        # Generate user preferences
        preferences = self._generate_preferences()

        return State(
            current_time="08:00",
            tasks=visible_tasks,
            inbox=visible_messages,
            preferences=preferences,
            hidden_tasks=hidden_tasks,
            delayed_inbox=delayed_messages,
        )

    def _generate_tasks(self, count: int, profile: dict) -> list:
        """Generate a list of task dicts."""
        tasks = []
        used_titles = set()

        for i in range(count):
            task_type = random.choices(
                ["meeting", "work", "personal"],
                weights=[0.4, 0.45, 0.15],
                k=1,
            )[0]

            # Pick title based on type
            title_pool = {
                "meeting": MEETING_TITLES,
                "work": WORK_TITLES,
                "personal": PERSONAL_TITLES,
            }[task_type]

            available = [t for t in title_pool if t not in used_titles]
            if not available:
                available = title_pool
            title = random.choice(available)
            used_titles.add(title)

            # Time slot â€” sometimes force conflicts
            if random.random() < profile["conflict_probability"] and tasks:
                # Reuse an existing task's time to create a conflict
                time_slot = random.choice(tasks)["time"]
            else:
                time_slot = random.choice(TIME_SLOTS[:14])  # 08:00â€“14:30 range

            # Priority
            if random.random() < profile["high_priority_ratio"]:
                priority = "high"
            else:
                priority = random.choice(["medium", "low"])

            # Duration
            duration = random.choice(profile["duration_choices"])

            tasks.append({
                "id": i,
                "title": title,
                "time": time_slot,
                "duration": duration,
                "priority": priority,
                "type": task_type,
                "status": "pending",
            })

        return tasks

    def _generate_messages(self, count: int, profile: dict) -> list:
        """Generate a list of inbox message dicts."""
        messages = []
        used_senders = set()

        for i in range(count):
            # Sender
            available_senders = [s for s in SENDERS if s not in used_senders]
            if not available_senders:
                available_senders = SENDERS
            sender = random.choice(available_senders)
            used_senders.add(sender)

            # Urgency
            if random.random() < profile["urgent_message_ratio"]:
                urgency = "high"
                content = random.choice(MESSAGE_CONTENTS_URGENT)
            else:
                urgency = random.choice(["medium", "low"])
                content = random.choice(MESSAGE_CONTENTS_NORMAL)

            messages.append({
                "id": i,
                "sender": sender,
                "content": content,
                "urgency": urgency,
                "replied": False,
            })

        return messages

    def _generate_preferences(self) -> dict:
        """Generate a randomized user preference profile."""
        # Pick 2â€“4 preferred meeting times
        preferred_times = random.sample(TIME_SLOTS[2:12], k=random.randint(2, 4))

        # Pick 1â€“2 focus hour blocks
        focus_start = random.choice(TIME_SLOTS[4:10])
        focus_idx = TIME_SLOTS.index(focus_start)
        focus_hours = TIME_SLOTS[focus_idx:focus_idx + 2]

        return {
            "preferred_meeting_times": sorted(preferred_times),
            "focus_hours": focus_hours,
            "priority_weight": {"high": 3, "medium": 2, "low": 1},
            "max_meetings_per_day": random.choice([4, 5, 6]),
            "preferred_break_after": random.choice([2, 3]),
        }

    def __repr__(self) -> str:
        return f"ScenarioGenerator(difficulty={self.difficulty})"


# ==== Source: env\assistant_env.py ====
"""
Executive Assistant Environment â€” OpenEnv-compliant RL environment.

Main entry point for the simulation. Orchestrates scenario generation,
action execution, reward computation, and observation delivery.

Supports:
    - Action masking (invalid action prevention)
    - Partial observability (hidden tasks, delayed inbox)
    - Curriculum learning (difficulty auto-scaling)
    - Multi-objective reward shaping
"""

from typing import Dict, Tuple, List, Optional








class ExecutiveAssistantEnv:
    """OpenEnv RL environment simulating an executive assistant.

    The agent must manage a day's schedule: complete tasks, handle inbox
    messages, resolve conflicts, and optimize for multiple objectives.

    Attributes:
        max_steps: Maximum steps per episode.
        difficulty: Current difficulty level.
        auto_curriculum: If True, difficulty increases automatically.
    """

    def __init__(
        self,
        difficulty: str = "medium",
        max_steps: int = 50,
        auto_curriculum: bool = False,
        seed: Optional[int] = None,
    ):
        """Initialize the environment.

        Args:
            difficulty: Starting difficulty ('easy', 'medium', 'hard').
            max_steps: Maximum steps before forced termination.
            auto_curriculum: Automatically increase difficulty over episodes.
            seed: Random seed for reproducibility.
        """
        self.max_steps = max_steps
        self.difficulty = difficulty
        self.auto_curriculum = auto_curriculum
        self.seed = seed

        self.generator = ScenarioGenerator(difficulty=difficulty, seed=seed)
        self.reward_engine = RewardEngine()
        self.scheduler = Scheduler()

        # Episode tracking
        self.state: Optional[State] = None
        self.steps = 0
        self.episode_reward = 0.0
        self.episode_count = 0
        self.episode_history: List[Dict] = []

        # Curriculum tracking
        self._consecutive_good_episodes = 0
        self._curriculum_threshold = 5  # Episodes before difficulty increase

    def reset(self) -> Dict:
        """Reset the environment and generate a new scenario.

        Returns:
            Initial observation dict.
        """
        # Auto-curriculum: increase difficulty if performing well
        if self.auto_curriculum and self.episode_count > 0:
            self._update_curriculum()

        self.state = self.generator.generate()
        self.steps = 0
        self.episode_reward = 0.0
        self.episode_count += 1

        obs = self.state.to_dict()
        obs["valid_actions"] = get_valid_actions(obs)
        obs["action_mask"] = get_action_mask(obs)
        obs["step"] = self.steps
        obs["difficulty"] = self.difficulty

        return obs

    def step(self, action) -> Tuple[Dict, float, bool, Dict]:
        """Execute one environment step.

        Args:
            action: Agent action (supports multiple formats via parse_action).

        Returns:
            Tuple of (observation, reward, done, info).
        """
        if self.state is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")

        self.steps += 1

        # Parse the action
        action_type, target_id = parse_action(action)

        # Apply action via scheduler
        result = self.scheduler.apply_action(self.state, action_type, target_id)

        # Compute reward
        reward = self.reward_engine.compute(
            self.state, action_type, target_id, result
        )
        self.episode_reward += reward

        # Check termination
        done = self.steps >= self.max_steps or self.state.is_terminal()

        # Build observation
        obs = self.state.to_dict()
        obs["valid_actions"] = get_valid_actions(obs)
        obs["action_mask"] = get_action_mask(obs)
        obs["step"] = self.steps
        obs["difficulty"] = self.difficulty

        # Build info dict
        info = {
            "action_type": action_type,
            "target_id": target_id,
            "action_success": result.get("success", False),
            "action_detail": result.get("detail", ""),
            "conflicts_created": result.get("conflicts_created", 0),
            "revealed_tasks": result.get("revealed_tasks", 0),
            "revealed_messages": result.get("revealed_messages", 0),
            "episode_reward": self.episode_reward,
            "steps_remaining": self.max_steps - self.steps,
        }

        # Episode summary on termination
        if done:
            info["episode_summary"] = self.reward_engine.compute_episode_summary(
                self.state
            )
            from env.utils import compute_metrics
            info["metrics"] = compute_metrics(self.state.to_dict())

            # Track episode for curriculum learning
            self.episode_history.append({
                "episode": self.episode_count,
                "reward": self.episode_reward,
                "difficulty": self.difficulty,
                "metrics": info["metrics"],
            })

        return obs, reward, done, info

    def get_valid_actions(self) -> List[Tuple[str, int]]:
        """Get valid actions for the current state."""
        if self.state is None:
            return [("defer_task", 0)]
        return get_valid_actions(self.state.to_dict())

    def get_action_mask(self) -> List[int]:
        """Get binary action mask for the current state."""
        if self.state is None:
            return [0] * 6
        return get_action_mask(self.state.to_dict())

    def get_state(self) -> Dict:
        """Get current observation (partial observability enforced)."""
        if self.state is None:
            return {}
        return self.state.to_dict()

    def get_full_state(self) -> Dict:
        """Get full state including hidden elements (for debugging)."""
        if self.state is None:
            return {}
        return self.state.full_dict()

    def get_conflict_graph(self) -> Dict[int, list]:
        """Get the current task conflict graph."""
        if self.state is None:
            return {}
        return self.scheduler.get_conflict_graph(self.state)

    def get_schedule_summary(self) -> list:
        """Get sorted schedule summary for visualization."""
        if self.state is None:
            return []
        return self.scheduler.get_schedule_summary(self.state)

    def _update_curriculum(self):
        """Auto-scale difficulty based on recent performance."""
        if not self.episode_history:
            return

        latest = self.episode_history[-1]
        metrics = latest.get("metrics", {})
        efficiency = metrics.get("efficiency_score", 0)

        if efficiency >= 60:
            self._consecutive_good_episodes += 1
        else:
            self._consecutive_good_episodes = 0

        if self._consecutive_good_episodes >= self._curriculum_threshold:
            if self.difficulty == "easy":
                self.difficulty = "medium"
                self.generator.set_difficulty("medium")
                self._consecutive_good_episodes = 0
            elif self.difficulty == "medium":
                self.difficulty = "hard"
                self.generator.set_difficulty("hard")
                self._consecutive_good_episodes = 0

    def __repr__(self) -> str:
        return (
            f"ExecutiveAssistantEnv("
            f"difficulty={self.difficulty}, "
            f"max_steps={self.max_steps}, "
            f"episode={self.episode_count})"
        )


# ==== Source: agents\random_agent.py ====
"""
Random baseline agent.

Selects uniformly random actions from the valid action set.
Uses action masking to ensure only legal actions are chosen.
"""

import random
from typing import Dict, Tuple


class RandomAgent:
    """Baseline agent that takes random valid actions.

    This agent serves as the performance lower bound.
    """

    def __init__(self, seed: int = None):
        if seed is not None:
            random.seed(seed)

    def act(self, state: Dict) -> Tuple[str, int]:
        """Choose a random valid action.

        Args:
            state: Observation dict from the environment.

        Returns:
            (action_type, target_id) tuple.
        """
        valid_actions = state.get("valid_actions", [])

        if valid_actions:
            return random.choice(valid_actions)

        # Fallback: pick from tasks or messages randomly
        tasks = state.get("tasks", [])
        inbox = state.get("inbox", [])
        pending = [t for t in tasks if t["status"] == "pending"]
        unreplied = [m for m in inbox if not m.get("replied", False)]

        actions = []
        for t in pending:
            actions.append(("complete_task", t["id"]))
            actions.append(("defer_task", t["id"]))
        for m in unreplied:
            actions.append(("send_reply", m["id"]))

        if actions:
            return random.choice(actions)

        return ("defer_task", 0)

    def __repr__(self):
        return "RandomAgent()"


# ==== Source: agents\rule_based_agent.py ====
"""
Rule-based heuristic agent.

Uses a priority-driven strategy:
    1. Complete high-priority tasks first.
    2. Reply to urgent messages.
    3. Schedule medium-priority tasks.
    4. Reply to normal messages.
    5. Defer or reject low-priority tasks.
"""

from typing import Dict, Tuple


class RuleBasedAgent:
    """Heuristic agent that follows a priority-based decision tree.

    This agent serves as a strong baseline â€” better than random,
    and provides a performance reference for the RL agent to surpass.
    """

    def act(self, state: Dict) -> Tuple[str, int]:
        """Choose an action based on priority heuristics.

        Args:
            state: Observation dict from the environment.

        Returns:
            (action_type, target_id) tuple.
        """
        tasks = state.get("tasks", [])
        inbox = state.get("inbox", [])

        pending = [t for t in tasks if t["status"] == "pending"]
        unreplied = [m for m in inbox if not m.get("replied", False)]

        # Priority 1: Complete high-priority pending tasks
        high_tasks = [t for t in pending if t["priority"] == "high"]
        if high_tasks:
            # Pick the earliest one
            target = min(high_tasks, key=lambda t: t["time"])
            return ("complete_task", target["id"])

        # Priority 2: Reply to urgent messages
        urgent_msgs = [m for m in unreplied if m.get("urgency") == "high"]
        if urgent_msgs:
            return ("send_reply", urgent_msgs[0]["id"])

        # Priority 3: Schedule medium-priority tasks
        medium_tasks = [t for t in pending if t["priority"] == "medium"]
        if medium_tasks:
            target = min(medium_tasks, key=lambda t: t["time"])
            return ("schedule_task", target["id"])

        # Priority 4: Reply to remaining messages
        if unreplied:
            return ("send_reply", unreplied[0]["id"])

        # Priority 5: Complete low-priority tasks
        low_tasks = [t for t in pending if t["priority"] == "low"]
        if low_tasks:
            return ("complete_task", low_tasks[0]["id"])

        # Fallback: Defer anything pending
        if pending:
            return ("defer_task", pending[0]["id"])

        return ("defer_task", 0)

    def __repr__(self):
        return "RuleBasedAgent()"


# ==== Source: agents\rl_agent.py ====
"""
Tabular Q-Learning RL agent.

Uses state hashing and epsilon-greedy exploration with action masking.
Designed as a lightweight RL agent that can learn effective strategies
without requiring deep learning frameworks.
"""

import random
import json
import hashlib
from typing import Dict, Tuple, Optional
from collections import defaultdict


class RLAgent:
    """Tabular Q-learning agent with epsilon-greedy exploration.

    Features:
        - State hashing for tabular lookup.
        - Action masking (only considers valid actions).
        - Epsilon decay for explore â†’ exploit transition.
        - Learning rate and discount factor tuning.
    """

    def __init__(
        self,
        learning_rate: float = 0.1,
        discount_factor: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        seed: Optional[int] = None,
    ):
        """Initialize the Q-learning agent.

        Args:
            learning_rate: Alpha for Q-value updates.
            discount_factor: Gamma for future reward discounting.
            epsilon: Initial exploration rate.
            epsilon_min: Minimum exploration rate.
            epsilon_decay: Multiplicative decay per episode.
            seed: Random seed.
        """
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Q-table: state_hash â†’ {action_key â†’ Q-value}
        self.q_table: Dict[str, Dict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )

        # Experience tracking
        self.last_state_hash: Optional[str] = None
        self.last_action_key: Optional[str] = None

        if seed is not None:
            random.seed(seed)

    def _hash_state(self, state: Dict) -> str:
        """Create a compact hash of the state for table lookup.

        We hash key features rather than the full state for generalization:
            - Current time
            - Number of pending/completed/missed tasks by priority
            - Number of unreplied messages by urgency
        """
        features = {
            "time": state.get("time", ""),
            "pending_high": sum(
                1 for t in state.get("tasks", [])
                if t["status"] == "pending" and t["priority"] == "high"
            ),
            "pending_med": sum(
                1 for t in state.get("tasks", [])
                if t["status"] == "pending" and t["priority"] == "medium"
            ),
            "pending_low": sum(
                1 for t in state.get("tasks", [])
                if t["status"] == "pending" and t["priority"] == "low"
            ),
            "completed": sum(
                1 for t in state.get("tasks", [])
                if t["status"] == "completed"
            ),
            "missed": sum(
                1 for t in state.get("tasks", [])
                if t["status"] == "missed"
            ),
            "urgent_unreplied": sum(
                1 for m in state.get("inbox", [])
                if m.get("urgency") == "high" and not m.get("replied", False)
            ),
            "normal_unreplied": sum(
                1 for m in state.get("inbox", [])
                if m.get("urgency") != "high" and not m.get("replied", False)
            ),
        }

        feature_str = json.dumps(features, sort_keys=True)
        return hashlib.md5(feature_str.encode()).hexdigest()[:12]

    def _action_key(self, action: Tuple[str, int]) -> str:
        """Convert action tuple to a string key for Q-table lookup."""
        return f"{action[0]}:{action[1]}"

    def _parse_action_key(self, key: str) -> Tuple[str, int]:
        """Convert action key back to tuple."""
        parts = key.split(":")
        return (parts[0], int(parts[1]))

    def act(self, state: Dict) -> Tuple[str, int]:
        """Choose an action using epsilon-greedy policy with action masking.

        Args:
            state: Observation dict from the environment.

        Returns:
            (action_type, target_id) tuple.
        """
        valid_actions = state.get("valid_actions", [])
        if not valid_actions:
            return ("defer_task", 0)

        state_hash = self._hash_state(state)

        # Epsilon-greedy exploration
        if random.random() < self.epsilon:
            action = random.choice(valid_actions)
        else:
            # Exploit: choose best Q-value among valid actions
            q_values = self.q_table[state_hash]
            best_action = None
            best_q = float("-inf")

            for va in valid_actions:
                ak = self._action_key(va)
                q = q_values[ak]
                if q > best_q:
                    best_q = q
                    best_action = va

            action = best_action if best_action else random.choice(valid_actions)

        # Store for learning
        self.last_state_hash = state_hash
        self.last_action_key = self._action_key(action)

        return action

    def learn(
        self,
        reward: float,
        next_state: Dict,
        done: bool,
    ):
        """Update Q-values using the Q-learning update rule.

        Q(s,a) â† Q(s,a) + Î±[r + Î³Â·max_a' Q(s',a') - Q(s,a)]

        Args:
            reward: Reward received from the last action.
            next_state: New observation after the action.
            done: Whether the episode ended.
        """
        if self.last_state_hash is None or self.last_action_key is None:
            return

        current_q = self.q_table[self.last_state_hash][self.last_action_key]

        if done:
            target = reward
        else:
            # Compute max Q-value for next state (among valid actions)
            next_hash = self._hash_state(next_state)
            next_valid = next_state.get("valid_actions", [])
            if next_valid:
                max_next_q = max(
                    self.q_table[next_hash][self._action_key(a)]
                    for a in next_valid
                )
            else:
                max_next_q = 0.0

            target = reward + self.gamma * max_next_q

        # Q-learning update
        self.q_table[self.last_state_hash][self.last_action_key] = (
            current_q + self.lr * (target - current_q)
        )

    def decay_epsilon(self):
        """Decay exploration rate after each episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def get_q_table_size(self) -> int:
        """Return the number of unique states seen."""
        return len(self.q_table)

    def get_stats(self) -> Dict:
        """Return agent statistics."""
        total_entries = sum(len(v) for v in self.q_table.values())
        return {
            "q_table_states": len(self.q_table),
            "q_table_entries": total_entries,
            "epsilon": round(self.epsilon, 4),
        }

    def __repr__(self):
        return (
            f"RLAgent(lr={self.lr}, gamma={self.gamma}, "
            f"epsilon={self.epsilon:.3f}, states={len(self.q_table)})"
        )


# ==== Source: ui\timeline.py ====
"""
Premium Gantt-style timeline visualization using Plotly.

Features:
    - Glassmorphic dark theme matching the UI
    - Color coding by priority and status
    - Conflict highlighting with red borders
    - Custom HH:MM time axis
    - Inbox summary bar chart
"""


from typing import List, Dict


# â”€â”€â”€ Premium Color Palette â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

PRIORITY_COLORS = {
    "high": "#f87171",
    "medium": "#fbbf24",
    "low": "#60a5fa",
}

STATUS_COLORS = {
    "completed": "#34d399",
    "scheduled": "#a78bfa",
    "pending": "#fbbf24",
    "missed": "#f87171",
    "deferred": "#94a3b8",
    "rejected": "#6b7280",
}

TYPE_LABELS = {
    "meeting": "Meeting",
    "work": "Work",
    "personal": "Personal",
}

PLOT_BG = "#0f1629"
PAPER_BG = "#0a0f1e"
GRID_COLOR = "rgba(148, 163, 184, 0.08)"
TEXT_COLOR = "#c7d2fe"
SUBTLE_TEXT = "#64748b"


def _time_to_minutes(time_str: str) -> int:
    h, m = map(int, time_str.split(":"))
    return h * 60 + m


def _minutes_to_time(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _add_minutes(time_str: str, minutes: int) -> str:
    return _minutes_to_time(_time_to_minutes(time_str) + minutes)


# â”€â”€â”€ Main Timeline â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def create_timeline(
    tasks: List[Dict],
    current_time: str = "08:00",
    title: str = "Executive Schedule Timeline",
    show_conflicts: bool = True,
) -> go.Figure:
    """Create a premium Gantt-style timeline."""

    fig = go.Figure()

    if not tasks:
        fig.add_annotation(
            text="No tasks scheduled yet",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=18, color=SUBTLE_TEXT, family="Inter"),
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor=PAPER_BG,
            plot_bgcolor=PLOT_BG,
            title=dict(text=title, font=dict(size=16, color=TEXT_COLOR, family="Inter")),
            height=200,
        )
        return fig

    sorted_tasks = sorted(tasks, key=lambda t: t.get("time", "08:00"))

    conflict_pairs = set()
    if show_conflicts:
        conflict_pairs = _find_conflict_pairs(sorted_tasks)

    for idx, task in enumerate(sorted_tasks):
        start_time = task.get("time", "08:00")
        duration = task.get("duration", 30)
        end_time = _add_minutes(start_time, duration)
        status = task.get("status", "pending")
        priority = task.get("priority", "medium")
        task_type = task.get("type", "work")
        task_title = task.get("title", f"Task {task.get('id', idx)}")
        task_id = task.get("id", idx)

        color = STATUS_COLORS.get(status, PRIORITY_COLORS.get(priority, "#60a5fa"))
        is_conflicted = any(task_id in pair for pair in conflict_pairs)
        border_color = "#ef4444" if is_conflicted else "rgba(255,255,255,0.1)"
        border_width = 3 if is_conflicted else 1

        type_label = TYPE_LABELS.get(task_type, "Task")
        label = f"{task_title}"

        hover_text = (
            f"<b>{task_title}</b><br>"
            f"<span style='color:#94a3b8'>Time:</span> {start_time} - {end_time} ({duration}min)<br>"
            f"<span style='color:#94a3b8'>Priority:</span> {priority.upper()}<br>"
            f"<span style='color:#94a3b8'>Status:</span> {status.upper()}<br>"
            f"<span style='color:#94a3b8'>Type:</span> {type_label}<br>"
            f"{'<span style=\"color:#ef4444\"><b>CONFLICT DETECTED</b></span>' if is_conflicted else '<span style=\"color:#34d399\">No conflict</span>'}"
        )

        start_mins = _time_to_minutes(start_time)

        fig.add_trace(go.Bar(
            x=[duration],
            y=[label],
            base=[start_mins],
            orientation="h",
            marker=dict(
                color=color,
                line=dict(color=border_color, width=border_width),
                opacity=0.88 if status != "missed" else 0.35,
                cornerradius=6,
            ),
            hovertext=hover_text,
            hoverinfo="text",
            showlegend=False,
            text=f"  {start_time} - {end_time}  ",
            textposition="inside",
            textfont=dict(color="white", size=11, family="Inter"),
        ))

    # "Now" indicator
    now_mins = _time_to_minutes(current_time)
    fig.add_shape(
        type="line",
        x0=now_mins, x1=now_mins,
        y0=-0.5, y1=len(sorted_tasks) - 0.5,
        line=dict(color="#818cf8", width=2, dash="dot"),
    )
    fig.add_annotation(
        x=now_mins, y=-0.6,
        text=f"NOW {current_time}",
        showarrow=False,
        font=dict(color="#818cf8", size=11, family="Inter", weight="bold" if hasattr(dict, '__call__') else None),
        bgcolor="rgba(129,140,248,0.1)",
        bordercolor="rgba(129,140,248,0.3)",
        borderwidth=1,
        borderpad=4,
    )

    # Time axis
    tick_vals = list(range(480, 1081, 30))  # 08:00 to 18:00
    tick_labels = [_minutes_to_time(m) for m in tick_vals]

    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=16, color=TEXT_COLOR, family="Inter"),
            x=0.01,
        ),
        xaxis=dict(
            tickvals=tick_vals,
            ticktext=tick_labels,
            range=[460, 1100],
            gridcolor=GRID_COLOR,
            tickfont=dict(color=SUBTLE_TEXT, size=10, family="Inter"),
            title=None,
        ),
        yaxis=dict(
            autorange="reversed",
            gridcolor=GRID_COLOR,
            tickfont=dict(color=TEXT_COLOR, size=11, family="Inter"),
            title=None,
        ),
        template="plotly_dark",
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
        height=max(280, len(sorted_tasks) * 48 + 120),
        margin=dict(l=220, r=40, t=60, b=50),
        barmode="overlay",
        hoverlabel=dict(
            bgcolor="#1e293b",
            bordercolor="rgba(255,255,255,0.1)",
            font=dict(color=TEXT_COLOR, size=12, family="Inter"),
        ),
    )

    # Status legend
    for status, color in STATUS_COLORS.items():
        fig.add_trace(go.Bar(
            x=[0], y=["_"],
            marker=dict(color=color),
            name=status.capitalize(),
            showlegend=True,
            visible="legendonly",
        ))

    # Conflict warning
    if conflict_pairs:
        fig.add_annotation(
            text=f"  {len(conflict_pairs)} conflict(s) detected  ",
            xref="paper", yref="paper",
            x=0.99, y=1.06,
            xanchor="right",
            showarrow=False,
            font=dict(size=12, color="#fca5a5", family="Inter"),
            bgcolor="rgba(239,68,68,0.12)",
            bordercolor="rgba(239,68,68,0.3)",
            borderwidth=1,
            borderpad=6,
        )

    fig.update_layout(
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.2,
            xanchor="center",
            x=0.5,
            font=dict(size=10, color=SUBTLE_TEXT, family="Inter"),
            bgcolor="rgba(0,0,0,0)",
        )
    )

    return fig


def _find_conflict_pairs(tasks: List[Dict]) -> set:
    conflicts = set()
    for i, t1 in enumerate(tasks):
        for t2 in tasks[i + 1:]:
            s1 = _time_to_minutes(t1.get("time", "08:00"))
            e1 = s1 + t1.get("duration", 30)
            s2 = _time_to_minutes(t2.get("time", "08:00"))
            e2 = s2 + t2.get("duration", 30)
            if s1 < e2 and s2 < e1:
                conflicts.add((t1.get("id", i), t2.get("id", i + 1)))
    return conflicts


# â”€â”€â”€ Inbox Summary Chart â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def create_inbox_summary(inbox: List[Dict]) -> go.Figure:
    """Create a premium inbox status chart."""

    fig = go.Figure()

    if not inbox:
        fig.add_annotation(
            text="No messages",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color=SUBTLE_TEXT, family="Inter"),
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor=PAPER_BG,
            plot_bgcolor=PLOT_BG,
            height=280,
        )
        return fig

    total = len(inbox)
    replied = sum(1 for m in inbox if m.get("replied", False))
    urgent = sum(1 for m in inbox if m.get("urgency") == "high")
    urgent_replied = sum(
        1 for m in inbox
        if m.get("urgency") == "high" and m.get("replied", False)
    )

    categories = ["Total", "Replied", "Urgent", "Urgent\nReplied"]
    values = [total, replied, urgent, urgent_replied]
    colors = ["#818cf8", "#34d399", "#f87171", "#fbbf24"]

    fig.add_trace(go.Bar(
        x=categories,
        y=values,
        marker=dict(
            color=colors,
            line=dict(color="rgba(255,255,255,0.05)", width=1),
            cornerradius=8,
            opacity=0.85,
        ),
        text=values,
        textposition="outside",
        textfont=dict(size=16, color=TEXT_COLOR, family="Inter", weight=700),
    ))

    fig.update_layout(
        title=dict(
            text="Inbox Status",
            font=dict(size=14, color=TEXT_COLOR, family="Inter"),
            x=0.01,
        ),
        template="plotly_dark",
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
        height=280,
        yaxis=dict(
            gridcolor=GRID_COLOR,
            tickfont=dict(color=SUBTLE_TEXT, size=10, family="Inter"),
            title=None,
        ),
        xaxis=dict(
            tickfont=dict(color=TEXT_COLOR, size=11, family="Inter"),
            title=None,
        ),
        margin=dict(l=40, r=20, t=50, b=40),
        hoverlabel=dict(
            bgcolor="#1e293b",
            font=dict(color=TEXT_COLOR, family="Inter"),
        ),
    )

    return fig


# ==== Source: ui\app.py ====
"""
Premium Gradio UI for the AI Executive Assistant Simulator.

Features a glassmorphic dark theme with smooth animations,
interactive agent comparison, and real-time schedule visualization.
"""

import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))











# â”€â”€â”€ Global State â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

env = None
agent = None
episode_rewards = []
step_log = []
cumulative_reward = 0.0


# â”€â”€â”€ Premium CSS â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* â”€â”€ Base â”€â”€ */
.gradio-container {
    background: linear-gradient(135deg, #0a0a1a 0%, #1a1040 30%, #0d1b3e 60%, #0a0a1a 100%) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    min-height: 100vh;
    --background-fill-primary: rgba(30, 30, 45, 0.4) !important;
    --background-fill-secondary: rgba(20, 20, 30, 0.6) !important;
    --border-color-primary: rgba(255, 255, 255, 0.1) !important;
    --block-background-fill: rgba(255, 255, 255, 0.03) !important;
/* â”€â”€ Glass Cards â”€â”€ */
.glass-card {
    background: rgba(255, 255, 255, 0.03) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 16px !important;
    backdrop-filter: blur(20px) !important;
    -webkit-backdrop-filter: blur(20px) !important;
    padding: 20px !important;
    transition: all 0.3s ease !important;
}
.glass-card:hover {
    border-color: rgba(139, 92, 246, 0.3) !important;
    background: rgba(255, 255, 255, 0.05) !important;
    box-shadow: 0 8px 32px rgba(139, 92, 246, 0.1) !important;
}

/* â”€â”€ Headings â”€â”€ */
h1, .title-text {
    background: linear-gradient(135deg, #a78bfa, #818cf8, #6366f1, #8b5cf6) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    background-clip: text !important;
    font-weight: 800 !important;
    letter-spacing: -0.5px !important;
}

/* â”€â”€ Buttons â”€â”€ */
.primary-btn {
    background: linear-gradient(135deg, #7c3aed, #6366f1, #8b5cf6) !important;
    border: none !important;
    color: white !important;
    font-weight: 600 !important;
    font-size: 15px !important;
    padding: 12px 28px !important;
    border-radius: 12px !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(124, 58, 237, 0.3) !important;
    letter-spacing: 0.3px !important;
}
.primary-btn:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(124, 58, 237, 0.5) !important;
}

.success-btn {
    background: linear-gradient(135deg, #059669, #10b981, #34d399) !important;
    border: none !important;
    color: white !important;
    font-weight: 600 !important;
    font-size: 15px !important;
    padding: 12px 28px !important;
    border-radius: 12px !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(5, 150, 105, 0.3) !important;
}
.success-btn:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(5, 150, 105, 0.5) !important;
}

.danger-btn {
    background: linear-gradient(135deg, #dc2626, #ef4444, #f87171) !important;
    border: none !important;
    color: white !important;
    font-weight: 600 !important;
    font-size: 15px !important;
    padding: 12px 28px !important;
    border-radius: 12px !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(220, 38, 38, 0.3) !important;
}
.danger-btn:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(220, 38, 38, 0.5) !important;
}

/* â”€â”€ Dropdowns â”€â”€ */
/* Handled by global dark mode */

/* â”€â”€ Labels â”€â”€ */
label, span[data-testid="block-info"] {
    color: #a5b4fc !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    text-transform: uppercase !important;
    letter-spacing: 0.8px !important;
}

/* â”€â”€ Markdown â”€â”€ */
.markdown-text, .prose {
    color: #c7d2fe !important;
}
.prose h1, .prose h2, .prose h3 {
    color: #e0e7ff !important;
}
.prose table {
    border-collapse: separate !important;
    border-spacing: 0 !important;
    border-radius: 12px !important;
    overflow: hidden !important;
}
.prose th {
    background: rgba(139, 92, 246, 0.15) !important;
    color: #c4b5fd !important;
    padding: 10px 16px !important;
    font-size: 12px !important;
    text-transform: uppercase !important;
    letter-spacing: 0.5px !important;
    border-bottom: 1px solid rgba(139, 92, 246, 0.2) !important;
}
.prose td {
    background: rgba(255, 255, 255, 0.02) !important;
    color: #e0e7ff !important;
    padding: 10px 16px !important;
    border-bottom: 1px solid rgba(255, 255, 255, 0.05) !important;
}
.prose code {
    background: rgba(139, 92, 246, 0.15) !important;
    color: #c4b5fd !important;
    padding: 2px 8px !important;
    border-radius: 6px !important;
    font-size: 13px !important;
}

/* â”€â”€ Code Block â”€â”€ */
.code-wrap, .cm-editor {
    background: rgba(0, 0, 0, 0.3) !important;
    border: 1px solid rgba(255, 255, 255, 0.06) !important;
    border-radius: 12px !important;
}

/* â”€â”€ Plot containers â”€â”€ */
.plot-container {
    background: transparent !important;
    border: 1px solid rgba(255, 255, 255, 0.06) !important;
    border-radius: 16px !important;
    overflow: hidden !important;
}

/* â”€â”€ Hide footer â”€â”€ */
footer { display: none !important; }

/* â”€â”€ Scrollbar â”€â”€ */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: rgba(0,0,0,0.2); }
::-webkit-scrollbar-thumb { background: rgba(139, 92, 246, 0.3); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: rgba(139, 92, 246, 0.5); }

/* â”€â”€ Tab styling â”€â”€ */
button[role="tab"] {
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    color: #94a3b8 !important;
    border-radius: 0 !important;
    font-weight: 600 !important;
    padding: 12px 24px !important;
    font-size: 14px !important;
    transition: all 0.3s ease !important;
}
button[role="tab"].selected {
    background: rgba(139, 92, 246, 0.05) !important;
    border-bottom: 2px solid #a78bfa !important;
    color: #e0e7ff !important;
}
button[role="tab"]:hover:not(.selected) {
    background: rgba(255, 255, 255, 0.02) !important;
    color: #c7d2fe !important;
}
div[role="tabpanel"] {
    background: rgba(255, 255, 255, 0.02) !important;
    border: 1px solid rgba(255, 255, 255, 0.06) !important;
    border-radius: 12px !important;
    padding: 12px !important;
    margin-top: 8px !important;
}
"""


# â”€â”€â”€ Helper: Agent factory â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _get_agent(agent_type: str):
    agents = {
        "Random Agent": RandomAgent(),
        "Rule-Based Agent": RuleBasedAgent(),
        "Q-Learning Agent": RLAgent(epsilon=0.1),
    }
    return agents.get(agent_type, RandomAgent())


AGENT_DESCRIPTIONS = {
    "Random Agent": "Picks random valid actions. Performance lower-bound baseline.",
    "Rule-Based Agent": "Priority-first heuristic: high tasks > urgent emails > medium tasks.",
    "Q-Learning Agent": "Learns from experience via tabular Q-learning with exploration.",
}

DIFFICULTY_INFO = {
    "Easy": "3-5 tasks, few conflicts, no hidden items",
    "Medium": "5-8 tasks, some conflicts, hidden tasks appear mid-day",
    "Hard": "8-12 tasks, many conflicts, lots of surprises",
}


# â”€â”€â”€ Core Functions â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def initialize(agent_type: str, difficulty: str):
    global env, agent, episode_rewards, step_log, cumulative_reward

    env = ExecutiveAssistantEnv(difficulty=difficulty.lower())
    agent = _get_agent(agent_type)
    episode_rewards = []
    step_log = []
    cumulative_reward = 0.0

    state = env.reset()

    state_json = json.dumps(state, indent=2, default=str)

    timeline_fig = create_timeline(
        state.get("tasks", []),
        current_time=state.get("time", "08:00"),
    )
    inbox_fig = create_inbox_summary(state.get("inbox", []))

    dashboard = _build_dashboard(state, 0, 0.0)
    tasks_html = _build_tasks_html(state)
    inbox_html = _build_inbox_html(state)

    log_msg = _format_log(
        "SYSTEM", "Episode Initialized",
        f"Agent: {agent_type} | Difficulty: {difficulty} | "
        f"Tasks: {len(state.get('tasks', []))} | Messages: {len(state.get('inbox', []))}",
        "info"
    )

    return state_json, timeline_fig, inbox_fig, dashboard, tasks_html, inbox_html, log_msg


def take_step():
    global env, agent, episode_rewards, step_log, cumulative_reward

    if env is None:
        empty = _empty_outputs()
        return (*empty, _format_log("ERROR", "Not Initialized", "Click Initialize first.", "error"))

    state = env.get_state()
    action = agent.act(state)
    next_state, reward, done, info = env.step(action)
    cumulative_reward += reward
    episode_rewards.append(reward)
    step_log.append(info)

    state_json = json.dumps(next_state, indent=2, default=str)
    timeline_fig = create_timeline(
        next_state.get("tasks", []),
        current_time=next_state.get("time", "08:00"),
    )
    inbox_fig = create_inbox_summary(next_state.get("inbox", []))
    dashboard = _build_dashboard(next_state, len(step_log), cumulative_reward)
    tasks_html = _build_tasks_html(next_state)
    inbox_html = _build_inbox_html(next_state)

    if done:
        metrics = info.get("metrics", {})
        log_msg = _format_log(
            "COMPLETE", f"Episode Finished in {len(step_log)} Steps",
            f"Total Reward: {cumulative_reward:+.1f} | "
            f"Completion: {metrics.get('task_completion_rate', 0):.0%} | "
            f"Efficiency: {metrics.get('efficiency_score', 0):.0f}/100",
            "success"
        )
    else:
        icon = "+" if info.get("action_success") else "x"
        log_msg = _format_log(
            f"STEP {len(step_log)}",
            f"{info.get('action_type', '?')} -> target #{info.get('target_id', '?')}",
            f"[{icon}] {info.get('action_detail', '')} | Reward: {reward:+.2f} | Total: {cumulative_reward:+.1f}",
            "success" if info.get("action_success") else "warning"
        )

    return state_json, timeline_fig, inbox_fig, dashboard, tasks_html, inbox_html, log_msg


def run_full_episode():
    global env, agent, episode_rewards, step_log, cumulative_reward

    if env is None:
        empty = _empty_outputs()
        return (*empty, _format_log("ERROR", "Not Initialized", "Click Initialize first.", "error"))

    done = False
    while not done:
        state = env.get_state()
        action = agent.act(state)
        next_state, reward, done, info = env.step(action)
        cumulative_reward += reward
        episode_rewards.append(reward)
        step_log.append(info)

    final_state = env.get_state()
    state_json = json.dumps(final_state, indent=2, default=str)
    timeline_fig = create_timeline(
        final_state.get("tasks", []),
        current_time=final_state.get("time", "08:00"),
    )
    inbox_fig = create_inbox_summary(final_state.get("inbox", []))
    dashboard = _build_dashboard(final_state, len(step_log), cumulative_reward)
    tasks_html = _build_tasks_html(final_state)
    inbox_html = _build_inbox_html(final_state)

    metrics = info.get("metrics", {})
    log_msg = _format_log(
        "AUTO-RUN COMPLETE",
        f"Finished in {len(step_log)} Steps",
        f"Total Reward: {cumulative_reward:+.1f} | "
        f"Completion: {metrics.get('task_completion_rate', 0):.0%} | "
        f"Hi-Priority: {metrics.get('high_priority_completion', 0):.0%} | "
        f"Msg Response: {metrics.get('message_response_rate', 0):.0%} | "
        f"Efficiency: {metrics.get('efficiency_score', 0):.0f}/100 | "
        f"Conflicts: {metrics.get('conflict_count', 0)}",
        "success"
    )

    return state_json, timeline_fig, inbox_fig, dashboard, tasks_html, inbox_html, log_msg


def _empty_outputs():
    return (
        "{}",
        create_timeline([]),
        create_inbox_summary([]),
        _build_dashboard({}, 0, 0.0),
        "_No tasks yet._",
        "_No messages yet._",
    )


# â”€â”€â”€ Formatters â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _format_log(tag: str, title: str, detail: str, level: str = "info") -> str:
    colors = {
        "info": "#818cf8",
        "success": "#34d399",
        "warning": "#fbbf24",
        "error": "#f87171",
    }
    color = colors.get(level, "#818cf8")
    return (
        f"### <span style='color:{color}'>[{tag}]</span> {title}\n\n"
        f"<span style='color:#94a3b8'>{detail}</span>"
    )


def _build_dashboard(state: dict, step: int, reward: float) -> str:
    tasks = state.get("tasks", [])
    inbox = state.get("inbox", [])

    total = len(tasks)
    pending = sum(1 for t in tasks if t.get("status") == "pending")
    completed = sum(1 for t in tasks if t.get("status") == "completed")
    missed = sum(1 for t in tasks if t.get("status") == "missed")
    total_msgs = len(inbox)
    unreplied = sum(1 for m in inbox if not m.get("replied", False))
    replied = total_msgs - unreplied

    time_val = state.get("time", "--:--")

    # Build metrics cards
    return f"""
<div style="display:grid; grid-template-columns: repeat(4, 1fr); gap:12px; margin:8px 0;">
  <div style="background:rgba(99,102,241,0.12); border:1px solid rgba(99,102,241,0.25); border-radius:14px; padding:16px; text-align:center;">
    <div style="font-size:12px; color:#a5b4fc; font-weight:600; text-transform:uppercase; letter-spacing:1px;">Time</div>
    <div style="font-size:28px; font-weight:800; color:#c7d2fe; margin-top:4px;">{time_val}</div>
  </div>
  <div style="background:rgba(16,185,129,0.12); border:1px solid rgba(16,185,129,0.25); border-radius:14px; padding:16px; text-align:center;">
    <div style="font-size:12px; color:#6ee7b7; font-weight:600; text-transform:uppercase; letter-spacing:1px;">Step</div>
    <div style="font-size:28px; font-weight:800; color:#a7f3d0; margin-top:4px;">{step}</div>
  </div>
  <div style="background:rgba(251,191,36,0.12); border:1px solid rgba(251,191,36,0.25); border-radius:14px; padding:16px; text-align:center;">
    <div style="font-size:12px; color:#fcd34d; font-weight:600; text-transform:uppercase; letter-spacing:1px;">Reward</div>
    <div style="font-size:28px; font-weight:800; color:#fef08a; margin-top:4px;">{reward:+.1f}</div>
  </div>
  <div style="background:rgba(244,63,94,0.12); border:1px solid rgba(244,63,94,0.25); border-radius:14px; padding:16px; text-align:center;">
    <div style="font-size:12px; color:#fda4af; font-weight:600; text-transform:uppercase; letter-spacing:1px;">Difficulty</div>
    <div style="font-size:28px; font-weight:800; color:#fecdd3; margin-top:4px;">{state.get('difficulty', 'N/A').upper() if 'difficulty' in state else (env.difficulty.upper() if env else 'N/A')}</div>
  </div>
</div>

<div style="display:grid; grid-template-columns: repeat(3, 1fr); gap:12px; margin-top:12px;">
  <div style="background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.06); border-radius:12px; padding:14px;">
    <div style="font-size:11px; color:#94a3b8; font-weight:600; text-transform:uppercase; letter-spacing:1px;">Tasks</div>
    <div style="display:flex; justify-content:space-between; margin-top:10px;">
      <span style="color:#fbbf24; font-weight:700;">{pending} pending</span>
      <span style="color:#34d399; font-weight:700;">{completed} done</span>
      <span style="color:#f87171; font-weight:700;">{missed} missed</span>
    </div>
    <div style="background:rgba(255,255,255,0.06); border-radius:8px; height:6px; margin-top:10px; overflow:hidden;">
      <div style="background:linear-gradient(90deg,#34d399,#10b981); height:100%; width:{int(completed/max(total,1)*100)}%; border-radius:8px;"></div>
    </div>
  </div>
  <div style="background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.06); border-radius:12px; padding:14px;">
    <div style="font-size:11px; color:#94a3b8; font-weight:600; text-transform:uppercase; letter-spacing:1px;">Inbox</div>
    <div style="display:flex; justify-content:space-between; margin-top:10px;">
      <span style="color:#818cf8; font-weight:700;">{total_msgs} total</span>
      <span style="color:#34d399; font-weight:700;">{replied} replied</span>
      <span style="color:#f87171; font-weight:700;">{unreplied} waiting</span>
    </div>
    <div style="background:rgba(255,255,255,0.06); border-radius:8px; height:6px; margin-top:10px; overflow:hidden;">
      <div style="background:linear-gradient(90deg,#818cf8,#6366f1); height:100%; width:{int(replied/max(total_msgs,1)*100)}%; border-radius:8px;"></div>
    </div>
  </div>
  <div style="background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.06); border-radius:12px; padding:14px;">
    <div style="font-size:11px; color:#94a3b8; font-weight:600; text-transform:uppercase; letter-spacing:1px;">Efficiency</div>
    <div style="font-size:24px; font-weight:800; color:#c7d2fe; margin-top:6px; text-align:center;">{int(completed/max(total,1)*100)}%</div>
    <div style="background:rgba(255,255,255,0.06); border-radius:8px; height:6px; margin-top:10px; overflow:hidden;">
      <div style="background:linear-gradient(90deg,#fbbf24,#f59e0b); height:100%; width:{int(completed/max(total,1)*100)}%; border-radius:8px;"></div>
    </div>
  </div>
</div>
"""


def _build_tasks_html(state: dict) -> str:
    tasks = state.get("tasks", [])
    if not tasks:
        return "_No tasks yet._"

    priority_colors = {"high": "#f87171", "medium": "#fbbf24", "low": "#60a5fa"}
    status_colors = {
        "pending": "#fbbf24", "completed": "#34d399", "scheduled": "#a78bfa",
        "missed": "#f87171", "deferred": "#94a3b8", "rejected": "#6b7280",
    }
    type_icons = {"meeting": "VIDEO", "work": "CODE", "personal": "USER"}

    rows = ""
    for t in sorted(tasks, key=lambda x: x.get("time", "")):
        p_color = priority_colors.get(t.get("priority", ""), "#94a3b8")
        s_color = status_colors.get(t.get("status", ""), "#94a3b8")
        icon = type_icons.get(t.get("type", ""), "DOT")
        dur = t.get("duration", 30)

        rows += f"""
    <div style="display:flex; align-items:center; padding:10px 14px; background:rgba(255,255,255,0.02);
                border-radius:10px; margin-bottom:6px; border-left:3px solid {p_color};
                transition:all 0.2s ease;">
      <div style="min-width:55px; color:#94a3b8; font-weight:600; font-size:13px; font-family:monospace;">{t.get('time','')}</div>
      <div style="min-width:40px; color:#64748b; font-size:10px; font-weight:600;">{dur}m</div>
      <div style="flex:1; color:#e0e7ff; font-weight:500; font-size:13px;">{t.get('title','Task')}</div>
      <div style="min-width:50px; text-align:center;">
        <span style="background:{p_color}22; color:{p_color}; padding:2px 10px; border-radius:10px;
                     font-size:10px; font-weight:700; text-transform:uppercase;">{t.get('priority','')}</span>
      </div>
      <div style="min-width:70px; text-align:center;">
        <span style="background:{s_color}22; color:{s_color}; padding:2px 10px; border-radius:10px;
                     font-size:10px; font-weight:700; text-transform:uppercase;">{t.get('status','')}</span>
      </div>
    </div>"""

    return f"""<div style="max-height:380px; overflow-y:auto; padding-right:4px;">{rows}</div>"""


def _build_inbox_html(state: dict) -> str:
    inbox = state.get("inbox", [])
    if not inbox:
        return "_No messages yet._"

    rows = ""
    for m in inbox:
        urgency = m.get("urgency", "low")
        replied = m.get("replied", False)
        u_color = "#f87171" if urgency == "high" else ("#fbbf24" if urgency == "medium" else "#60a5fa")
        r_color = "#34d399" if replied else "#64748b"
        r_text = "REPLIED" if replied else "PENDING"

        rows += f"""
    <div style="display:flex; align-items:center; padding:10px 14px; background:rgba(255,255,255,0.02);
                border-radius:10px; margin-bottom:6px; border-left:3px solid {u_color};
                transition:all 0.2s ease;">
      <div style="min-width:120px; color:#c7d2fe; font-weight:600; font-size:13px;">{m.get('sender','Unknown')}</div>
      <div style="flex:1; color:#94a3b8; font-size:12px; overflow:hidden; white-space:nowrap; text-overflow:ellipsis;">{m.get('content','')}</div>
      <div style="min-width:50px; text-align:center;">
        <span style="background:{u_color}22; color:{u_color}; padding:2px 10px; border-radius:10px;
                     font-size:10px; font-weight:700; text-transform:uppercase;">{urgency}</span>
      </div>
      <div style="min-width:65px; text-align:center;">
        <span style="background:{r_color}22; color:{r_color}; padding:2px 10px; border-radius:10px;
                     font-size:10px; font-weight:700;">{r_text}</span>
      </div>
    </div>"""

    return f"""<div style="max-height:300px; overflow-y:auto; padding-right:4px;">{rows}</div>"""


# â”€â”€â”€ Build UI â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def build_ui():
    with gr.Blocks(title="AI Executive Assistant Simulator") as demo:

        # â”€â”€ Header â”€â”€
        gr.HTML("""
        <div style="text-align:center; padding:30px 20px 10px;">
            <div style="font-size:48px; margin-bottom:8px;">ðŸ¤–</div>
            <h1 style="font-size:36px; font-weight:800; margin:0;
                        background:linear-gradient(135deg,#a78bfa,#818cf8,#6366f1);
                        -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
                AI Executive Assistant
            </h1>
            <p style="color:#94a3b8; font-size:15px; margin-top:6px; font-weight:400;">
                OpenEnv RL Environment &mdash; Watch AI agents learn to manage schedules, emails & priorities
            </p>
        </div>
        """)

        # â”€â”€ Control Panel â”€â”€
        with gr.Row(equal_height=True):
            with gr.Column(scale=1, min_width=300, elem_classes=["glass-card"]):
                gr.HTML("""
                <div style="display:flex; align-items:center; margin-bottom:16px;">
                    <div style="background:rgba(139,92,246,0.2); padding:8px; border-radius:8px; margin-right:12px;">
                        âš™ï¸
                    </div>
                    <div style="font-size:14px; color:#c4b5fd; font-weight:700; text-transform:uppercase; letter-spacing:1.5px;">
                        Control Panel
                    </div>
                </div>
                """)

                agent_selector = gr.Dropdown(
                    choices=["Random Agent", "Rule-Based Agent", "Q-Learning Agent"],
                    value="Rule-Based Agent",
                    label="ðŸ¤– Agent Type",
                    info="Select which AI agent controls the assistant",
                )
                
                gr.HTML("<div style='height:4px'></div>")
                
                difficulty_selector = gr.Dropdown(
                    choices=["Easy", "Medium", "Hard"],
                    value="Medium",
                    label="ðŸŽ¯ Difficulty",
                    info="Controls task count, conflicts, and hidden items",
                )

                gr.HTML("<div style='height:8px'></div>")

                init_btn = gr.Button(
                    "Initialize New Episode",
                    variant="primary",
                    elem_classes=["primary-btn"],
                )
                with gr.Row():
                    step_btn = gr.Button(
                        "Step Forward",
                        variant="secondary",
                        elem_classes=["success-btn"],
                    )
                    run_btn = gr.Button(
                        "Run All Steps",
                        variant="stop",
                        elem_classes=["danger-btn"],
                    )

            with gr.Column(scale=3):
                action_log = gr.Markdown(
                    value=_format_log(
                        "WELCOME",
                        "Ready to simulate",
                        "Select an agent and difficulty, then click Initialize to begin.",
                        "info"
                    ),
                )
                dashboard = gr.HTML(
                    value=_build_dashboard({}, 0, 0.0),
                )

        # â”€â”€ Main Content Tabs â”€â”€
        with gr.Tabs():
            with gr.Tab("Schedule Timeline"):
                timeline_plot = gr.Plot(label="Schedule Timeline", show_label=False)

            with gr.Tab("Task List"):
                tasks_display = gr.HTML(value="_No tasks yet._")

            with gr.Tab("Inbox"):
                with gr.Row():
                    with gr.Column(scale=2):
                        inbox_display = gr.HTML(value="_No messages yet._")
                    with gr.Column(scale=1):
                        inbox_plot = gr.Plot(label="Inbox Summary", show_label=False)

            with gr.Tab("Raw State (JSON)"):
                state_display = gr.Code(
                    value="{}",
                    language="json",
                    label="Observation Space",
                    lines=20,
                )

        # â”€â”€ Footer â”€â”€
        gr.HTML("""
        <div style="text-align:center; padding:24px 0 12px; border-top:1px solid rgba(255,255,255,0.05); margin-top:24px;">
            <span style="color:#4b5563; font-size:12px;">
                Built with OpenEnv + Gradio + Plotly &nbsp;|&nbsp;
                Reinforcement Learning Executive Assistant Simulator
            </span>
        </div>
        """)

        # â”€â”€ Event Handlers â”€â”€
        outputs = [state_display, timeline_plot, inbox_plot, dashboard, tasks_display, inbox_display, action_log]

        init_btn.click(fn=initialize, inputs=[agent_selector, difficulty_selector], outputs=outputs)
        step_btn.click(fn=take_step, inputs=[], outputs=outputs)
        run_btn.click(fn=run_full_episode, inputs=[], outputs=outputs)

    return demo


# â”€â”€â”€ Entry Point â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

if __name__ == "__main__":
    demo = build_ui()
    my_theme = gr.themes.Soft(
        primary_hue="violet",
        secondary_hue="indigo",
        neutral_hue="slate",
    ).set(
        body_background_fill="*background_fill_primary",
        block_background_fill="rgba(255, 255, 255, 0.03)",
        block_border_color="rgba(255, 255, 255, 0.08)",
        input_background_fill="rgba(255, 255, 255, 0.05)",
        input_background_fill_hover="rgba(255, 255, 255, 0.08)",
        border_color_primary="rgba(255, 255, 255, 0.1)",
        body_text_color="#e0e7ff",
        color_accent_soft="rgba(139, 92, 246, 0.15)",
        checkbox_background_color="rgba(255, 255, 255, 0.05)",
        slider_color="*primary_600",
        shadow_drop="none",
        border_color_accent="rgba(139, 92, 246, 0.5)",
    )

    demo.launch(share=True, quiet=True)

        server_name="0.0.0.0",
        share=False,
        theme=my_theme,
        css=CUSTOM_CSS,
    )




