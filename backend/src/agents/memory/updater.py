"""Memory updater for reading, writing, and updating memory data."""

import json
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from src.agents.memory.decay import MemoryDecayEngine
from src.agents.memory.prompt import (
    MEMORY_UPDATE_PROMPT,
    format_conversation_for_update,
)
from src.config.memory_config import get_memory_config
from src.config.paths import get_paths
from src.models import create_chat_model

# Thread-level write lock: protects the read-modify-write cycle.
# LLM calls are performed OUTSIDE the lock (they are slow);
# only the final "re-read file → apply → write" section is locked.
_memory_write_lock = threading.Lock()


def _get_memory_file_path() -> Path:
    """Get the path to the memory file."""
    config = get_memory_config()
    if config.storage_path:
        p = Path(config.storage_path)
        # Absolute path: use as-is; relative path: resolve against base_dir
        return p if p.is_absolute() else get_paths().base_dir / p
    return get_paths().memory_file


def _create_empty_memory() -> dict[str, Any]:
    """Create an empty memory structure."""
    return {
        "version": "1.0",
        "lastUpdated": datetime.utcnow().isoformat() + "Z",
        "user": {
            "workContext": {"summary": "", "updatedAt": ""},
            "personalContext": {"summary": "", "updatedAt": ""},
            "topOfMind": {"summary": "", "updatedAt": ""},
        },
        "history": {
            "recentMonths": {"summary": "", "updatedAt": ""},
            "earlierContext": {"summary": "", "updatedAt": ""},
            "longTermBackground": {"summary": "", "updatedAt": ""},
        },
        "facts": [],
    }


# Global memory data cache
_memory_data: dict[str, Any] | None = None
# Track file modification time for cache invalidation
_memory_file_mtime: float | None = None


def get_memory_data() -> dict[str, Any]:
    """Get the current memory data (cached with file modification time check).

    The cache is automatically invalidated if the memory file has been modified
    since the last load, ensuring fresh data is always returned.

    Returns:
        The memory data dictionary.
    """
    global _memory_data, _memory_file_mtime

    file_path = _get_memory_file_path()

    # Get current file modification time
    try:
        current_mtime = file_path.stat().st_mtime if file_path.exists() else None
    except OSError:
        current_mtime = None

    # Invalidate cache if file has been modified or doesn't exist
    if _memory_data is None or _memory_file_mtime != current_mtime:
        _memory_data = _load_memory_from_file()
        _memory_file_mtime = current_mtime

    return _memory_data


def reload_memory_data() -> dict[str, Any]:
    """Reload memory data from file, forcing cache invalidation.

    Returns:
        The reloaded memory data dictionary.
    """
    global _memory_data, _memory_file_mtime

    file_path = _get_memory_file_path()
    _memory_data = _load_memory_from_file()

    # Update file modification time after reload
    try:
        _memory_file_mtime = file_path.stat().st_mtime if file_path.exists() else None
    except OSError:
        _memory_file_mtime = None

    return _memory_data


def _load_memory_from_file() -> dict[str, Any]:
    """Load memory data from file.

    Returns:
        The memory data dictionary.
    """
    file_path = _get_memory_file_path()

    if not file_path.exists():
        return _create_empty_memory()

    try:
        with open(file_path, encoding="utf-8") as f:
            data = json.load(f)
        return data
    except (json.JSONDecodeError, OSError) as e:
        print(f"Failed to load memory file: {e}")
        return _create_empty_memory()


def _save_memory_to_file(memory_data: dict[str, Any]) -> bool:
    """Save memory data to file and update cache.

    Args:
        memory_data: The memory data to save.

    Returns:
        True if successful, False otherwise.
    """
    global _memory_data, _memory_file_mtime
    file_path = _get_memory_file_path()

    try:
        # Ensure directory exists
        file_path.parent.mkdir(parents=True, exist_ok=True)

        # Update lastUpdated timestamp
        memory_data["lastUpdated"] = datetime.utcnow().isoformat() + "Z"

        # Write atomically using temp file
        temp_path = file_path.with_suffix(".tmp")
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(memory_data, f, indent=2, ensure_ascii=False)

        # Rename temp file to actual file (atomic on most systems)
        temp_path.replace(file_path)

        # Update cache and file modification time
        _memory_data = memory_data
        try:
            _memory_file_mtime = file_path.stat().st_mtime
        except OSError:
            _memory_file_mtime = None

        print(f"Memory saved to {file_path}")
        return True
    except OSError as e:
        print(f"Failed to save memory file: {e}")
        return False


class MemoryUpdater:
    """Updates memory using LLM based on conversation context."""

    def __init__(self, model_name: str | None = None):
        """Initialize the memory updater.

        Args:
            model_name: Optional model name to use. If None, uses config or default.
        """
        self._model_name = model_name

    def _get_model(self):
        """Get the model for memory updates."""
        config = get_memory_config()
        model_name = self._model_name or config.model_name
        return create_chat_model(name=model_name, thinking_enabled=False)

    def update_memory(self, messages: list[Any], thread_id: str | None = None) -> bool:
        """Update memory based on conversation messages.

        The LLM call is performed outside the write lock to avoid holding
        the lock for seconds.  Only the final read-apply-write step is
        protected by the lock, preventing concurrent threads from
        silently overwriting each other's updates (TOCTOU race).

        Args:
            messages: List of conversation messages.
            thread_id: Optional thread ID for tracking source.

        Returns:
            True if update was successful, False otherwise.
        """
        config = get_memory_config()
        if not config.enabled:
            return False

        if not messages:
            return False

        try:
            # Format conversation for prompt (no lock needed)
            conversation_text = format_conversation_for_update(messages)
            if not conversation_text.strip():
                return False

            # Get current time for time-aware memory classification
            now = datetime.utcnow()
            current_date = now.strftime("%Y-%m-%d")
            current_time = now.strftime("%H:%M:%S UTC")

            # Build prompt using a snapshot for context (outside lock — slow path)
            snapshot = get_memory_data()
            prompt = MEMORY_UPDATE_PROMPT.format(
                current_memory=json.dumps(snapshot, indent=2),
                conversation=conversation_text,
                current_date=current_date,
                current_time=current_time,
            )

            # Call LLM — can take 3-10 s, must be outside the lock
            model = self._get_model()
            response = model.invoke(prompt)
            response_text = str(response.content).strip()

            # Strip markdown code fences if present
            if response_text.startswith("```"):
                lines = response_text.split("\n")
                response_text = "\n".join(lines[1:-1] if lines[-1] == "```" else lines[1:])

            update_data = json.loads(response_text)

            # --- Write lock: re-read latest state, apply, write ---
            # Re-reading inside the lock ensures we never overwrite a
            # concurrent update that arrived while the LLM was running.
            if config.enable_write_lock:
                with _memory_write_lock:
                    current_memory = _load_memory_from_file()
                    updated_memory = self._apply_updates(current_memory, update_data, thread_id)
                    return _save_memory_to_file(updated_memory)
            else:
                current_memory = _load_memory_from_file()
                updated_memory = self._apply_updates(current_memory, update_data, thread_id)
                return _save_memory_to_file(updated_memory)

        except json.JSONDecodeError as e:
            print(f"Failed to parse LLM response for memory update: {e}")
            return False
        except Exception as e:
            print(f"Memory update failed: {e}")
            return False

    def _apply_updates(
        self,
        current_memory: dict[str, Any],
        update_data: dict[str, Any],
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        """Apply LLM-generated updates to memory.

        Steps:
        1. Update user context and history sections.
        2. Remove explicitly flagged facts.
        3. Add new facts with decay metadata (via MemoryDecayEngine).
        4. Run decay pass to refresh scores and remove stale facts.
        5. Enforce max_facts limit using decay score (not raw confidence).
        6. Auto-expire topOfMind if not updated recently.

        Args:
            current_memory: Current memory data (read fresh inside write lock).
            update_data: Structured updates returned by the LLM.
            thread_id: Optional thread ID for provenance tracking.

        Returns:
            Updated memory data ready to be persisted.
        """
        config = get_memory_config()
        now = datetime.utcnow().isoformat() + "Z"
        decay_engine = MemoryDecayEngine()

        # ------------------------------------------------------------------
        # Normalize update_data structure (handle LLM returning nested format)
        # LLM sometimes nests history/newFacts/factsToRemove inside "user"
        # ------------------------------------------------------------------
        user_data = update_data.get("user", {})

        # Try top-level first, then fall back to nested in user
        history_updates = update_data.get("history") or user_data.get("history", {})
        new_facts = update_data.get("newFacts") or user_data.get("newFacts", [])
        facts_to_remove = update_data.get("factsToRemove") or user_data.get("factsToRemove", [])

        # ------------------------------------------------------------------
        # 1. Update user context sections
        # ------------------------------------------------------------------
        for section in ["workContext", "personalContext", "topOfMind"]:
            section_data = user_data.get(section, {})
            if section_data.get("shouldUpdate") and section_data.get("summary"):
                current_memory["user"][section] = {
                    "summary": section_data["summary"],
                    "updatedAt": now,
                }

        # ------------------------------------------------------------------
        # 2. Update history sections
        # ------------------------------------------------------------------
        for section in ["recentMonths", "earlierContext", "longTermBackground"]:
            section_data = history_updates.get(section, {})
            if section_data.get("shouldUpdate") and section_data.get("summary"):
                current_memory["history"][section] = {
                    "summary": section_data["summary"],
                    "updatedAt": now,
                }

        # ------------------------------------------------------------------
        # 3. Remove explicitly flagged facts
        # ------------------------------------------------------------------
        if facts_to_remove:
            facts_to_remove_set = set(facts_to_remove)
            current_memory["facts"] = [
                f for f in current_memory.get("facts", [])
                if f.get("id") not in facts_to_remove_set
            ]

        # ------------------------------------------------------------------
        # 4. Add new facts with decay metadata
        # ------------------------------------------------------------------
        for fact in new_facts:
            confidence = fact.get("confidence", 0.5)
            if confidence >= config.fact_confidence_threshold:
                fact_entry: dict[str, Any] = {
                    "id": f"fact_{uuid.uuid4().hex[:8]}",
                    "content": fact.get("content", ""),
                    "category": fact.get("category", "context"),
                    "confidence": confidence,
                    "createdAt": now,
                    "source": thread_id or "unknown",
                }
                # Forward any LLM-provided validity_type hint
                if fact.get("validity_type"):
                    fact_entry["validity_type"] = fact["validity_type"]
                # Classify, set expiry, and init decay tracking
                decay_engine.prepare_new_fact(fact_entry)
                current_memory["facts"].append(fact_entry)

        # ------------------------------------------------------------------
        # 5. Run decay pass (refresh scores, remove stale facts)
        # ------------------------------------------------------------------
        if config.decay_enabled:
            current_memory = decay_engine.process_decay(current_memory)

        # ------------------------------------------------------------------
        # 6. Enforce max_facts limit — rank by decay score, not raw confidence
        # ------------------------------------------------------------------
        if len(current_memory["facts"]) > config.max_facts:
            current_memory["facts"] = decay_engine.sort_facts_by_score(
                current_memory["facts"]
            )[: config.max_facts]

        # ------------------------------------------------------------------
        # 7. Auto-expire topOfMind if stale
        # ------------------------------------------------------------------
        top_of_mind = current_memory["user"].get("topOfMind", {})
        updated_at_str = top_of_mind.get("updatedAt", "")
        if updated_at_str:
            try:
                last_update = datetime.fromisoformat(updated_at_str.rstrip("Z"))
                if (datetime.utcnow() - last_update).days > config.top_of_mind_expiry_days:
                    current_memory["user"]["topOfMind"]["summary"] = ""
                    print(
                        f"[MemoryUpdater] topOfMind auto-cleared "
                        f"(not updated for >{config.top_of_mind_expiry_days} days)"
                    )
            except ValueError:
                pass

        return current_memory


def update_memory_from_conversation(messages: list[Any], thread_id: str | None = None) -> bool:
    """Convenience function to update memory from a conversation.

    Args:
        messages: List of conversation messages.
        thread_id: Optional thread ID.

    Returns:
        True if successful, False otherwise.
    """
    updater = MemoryUpdater()
    return updater.update_memory(messages, thread_id)


def record_facts_access(fact_ids: list[str]) -> int:
    """Record that specific facts were accessed (injected into prompt).

    This implements recall reinforcement: facts that are frequently accessed
    get their decay score boosted and expiry extended.

    Thread-safe: uses the same write lock as memory updates.

    Args:
        fact_ids: List of fact IDs that were accessed.

    Returns:
        Number of facts successfully updated.
    """
    if not fact_ids:
        return 0

    config = get_memory_config()
    if not config.enabled or not config.decay_enabled:
        return 0

    decay_engine = MemoryDecayEngine()
    updated_count = 0

    try:
        if config.enable_write_lock:
            with _memory_write_lock:
                memory_data = _load_memory_from_file()
                facts = memory_data.get("facts", [])

                for fact in facts:
                    if fact.get("id") in fact_ids:
                        decay_engine.update_fact_access(fact)
                        updated_count += 1

                if updated_count > 0:
                    _save_memory_to_file(memory_data)
                    print(f"[MemoryUpdater] Recorded access for {updated_count} facts (recall reinforcement)")
        else:
            memory_data = _load_memory_from_file()
            facts = memory_data.get("facts", [])

            for fact in facts:
                if fact.get("id") in fact_ids:
                    decay_engine.update_fact_access(fact)
                    updated_count += 1

            if updated_count > 0:
                _save_memory_to_file(memory_data)
                print(f"[MemoryUpdater] Recorded access for {updated_count} facts (recall reinforcement)")

    except Exception as e:
        print(f"[MemoryUpdater] Failed to record fact access: {e}")

    return updated_count


# ---------------------------------------------------------------------------
# Periodic Decay Cleanup Task
# ---------------------------------------------------------------------------

_periodic_cleanup_thread: threading.Thread | None = None
_periodic_cleanup_stop_event = threading.Event()


def run_periodic_decay_cleanup() -> int:
    """Run a single decay cleanup pass on memory data.

    This function is called periodically to clean up expired facts
    even when the user hasn't triggered a memory update.

    Returns:
        Number of facts removed.
    """
    config = get_memory_config()
    if not config.enabled or not config.decay_enabled:
        return 0

    decay_engine = MemoryDecayEngine()
    removed_count = 0

    try:
        if config.enable_write_lock:
            with _memory_write_lock:
                memory_data = _load_memory_from_file()
                initial_count = len(memory_data.get("facts", []))
                memory_data = decay_engine.process_decay(memory_data)
                final_count = len(memory_data.get("facts", []))
                removed_count = initial_count - final_count

                if removed_count > 0:
                    _save_memory_to_file(memory_data)
                    print(f"[PeriodicCleanup] Removed {removed_count} decayed facts")
        else:
            memory_data = _load_memory_from_file()
            initial_count = len(memory_data.get("facts", []))
            memory_data = decay_engine.process_decay(memory_data)
            final_count = len(memory_data.get("facts", []))
            removed_count = initial_count - final_count

            if removed_count > 0:
                _save_memory_to_file(memory_data)
                print(f"[PeriodicCleanup] Removed {removed_count} decayed facts")

    except Exception as e:
        print(f"[PeriodicCleanup] Failed to run decay cleanup: {e}")

    return removed_count


def _periodic_cleanup_worker(interval_hours: int) -> None:
    """Background worker for periodic decay cleanup.

    Args:
        interval_hours: Hours to wait between cleanup runs.
    """
    import time

    while not _periodic_cleanup_stop_event.is_set():
        # Wait for the interval, but check stop event every minute
        for _ in range(interval_hours * 60):
            if _periodic_cleanup_stop_event.is_set():
                return
            time.sleep(60)

        # Run cleanup
        if not _periodic_cleanup_stop_event.is_set():
            try:
                run_periodic_decay_cleanup()
            except Exception as e:
                print(f"[PeriodicCleanup] Error in cleanup worker: {e}")


def start_periodic_cleanup() -> None:
    """Start the periodic decay cleanup background task.

    This should be called once during application startup.
    """
    global _periodic_cleanup_thread

    config = get_memory_config()
    if not config.enabled or not config.decay_enabled:
        print("[PeriodicCleanup] Memory decay disabled, not starting cleanup task")
        return

    if not config.periodic_cleanup_enabled:
        print("[PeriodicCleanup] Periodic cleanup disabled by config")
        return

    if _periodic_cleanup_thread is not None and _periodic_cleanup_thread.is_alive():
        print("[PeriodicCleanup] Task already running")
        return

    _periodic_cleanup_stop_event.clear()
    _periodic_cleanup_thread = threading.Thread(
        target=_periodic_cleanup_worker,
        args=(config.periodic_cleanup_interval_hours,),
        daemon=True,
        name="memory-periodic-cleanup",
    )
    _periodic_cleanup_thread.start()
    print(
        f"[PeriodicCleanup] Started background task "
        f"(interval: {config.periodic_cleanup_interval_hours} hours)"
    )


def stop_periodic_cleanup() -> None:
    """Stop the periodic decay cleanup background task.

    This should be called during application shutdown.
    """
    global _periodic_cleanup_thread

    if _periodic_cleanup_thread is None:
        return

    _periodic_cleanup_stop_event.set()

    if _periodic_cleanup_thread.is_alive():
        _periodic_cleanup_thread.join(timeout=5)

    _periodic_cleanup_thread = None
    print("[PeriodicCleanup] Stopped background task")
