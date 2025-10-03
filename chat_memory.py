# chat_memory.py
from typing import List, Tuple

class ChatMemory:
    """
    Stores last N user-bot pairs (sliding window).
    get_context() returns a prompt-friendly string.
    """
    def __init__(self, max_pairs: int = 3):
        self.max_pairs = max_pairs
        self.pairs: List[Tuple[str, str]] = []

    def add(self, user_text: str, bot_text: str):
        self.pairs.append((user_text, bot_text))
        # keep only last `max_pairs`
        self.pairs = self.pairs[-self.max_pairs:]

    def get_context(self) -> str:
        """
        Returns something like:
        User: Hi
        Bot: Hello!
        User: How are you?
        Bot: I'm fine.
        """
        lines = []
        for u, b in self.pairs:
            lines.append(f"User: {u}")
            lines.append(f"Bot: {b}")
        return "\n".join(lines) + ("\n" if lines else "")
