"""Bounded SQLite queue of questions that need a person, and their corrections."""

import json
import sqlite3
import threading
from pathlib import Path

MAX_ITEMS = 500
MAX_STORED_BODY = 5000


class ReviewStore:
    """Keeps the newest max_items review items; older ones are deleted."""

    def __init__(self, path: Path, max_items: int = MAX_ITEMS):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.max_items = max_items
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        with self.db:
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS items ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT DEFAULT CURRENT_TIMESTAMP, "
                "title TEXT, body TEXT, suggestions TEXT, confidence REAL, corrected TEXT)"
            )

    def add(self, title: str, body: str, suggestions: list, confidence: float) -> int:
        """Queue one item and drop the oldest beyond the limit."""
        with self.lock, self.db:
            new = self.db.execute(
                "INSERT INTO items (title, body, suggestions, confidence) VALUES (?, ?, ?, ?)",
                (title, body[:MAX_STORED_BODY], json.dumps(suggestions), confidence),
            ).lastrowid
            self.db.execute("DELETE FROM items WHERE id <= ?", (new - self.max_items,))
        return new

    def pending(self, limit: int = 20) -> list[dict]:
        """Uncorrected items, newest first."""
        with self.lock:
            rows = self.db.execute(
                "SELECT id, title, body, suggestions, confidence FROM items "
                "WHERE corrected IS NULL ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {"id": i, "title": t, "body": b, "suggestions": json.loads(s), "confidence": c}
            for i, t, b, s, c in rows
        ]

    def correct(self, item_id: int, tags: list[str]) -> bool:
        """Save the correction once; False if the item is gone or already corrected."""
        with self.lock, self.db:
            done = self.db.execute(
                "UPDATE items SET corrected = ? WHERE id = ? AND corrected IS NULL",
                (json.dumps(tags), item_id),
            )
        return done.rowcount == 1

    def close(self) -> None:
        """Release the database file."""
        self.db.close()
