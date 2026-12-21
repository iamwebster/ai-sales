"""Persistent conversation state and manager notifications."""

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field

from bot.profile import ROOT


@dataclass
class PendingDelivery:
    details: dict[str, str]
    draft_id: str | None = None
    retry_id: int | None = None


@dataclass
class Conversation:
    history: list[dict[str, str]] = field(default_factory=list)
    draft_id: str | None = None
    details: dict[str, str] = field(default_factory=dict)
    pending_delivery: PendingDelivery | None = None
    option_question: str = ""
    option_service: str = ""
    services: dict[str, str] = field(default_factory=dict)
    handoff_offered: bool = False
    submitted_id: int | None = None

    def start_draft(self, *, preserve_history: bool = False) -> None:
        history = self.history.copy() if preserve_history else []
        self.clear_draft()
        self.history = history
        self.draft_id = uuid.uuid4().hex

    def clear_draft(self) -> None:
        self.draft_id = None
        self.details.clear()
        self.history.clear()
        self.pending_delivery = None
        self.option_question = ""
        self.option_service = ""
        self.services.clear()
        self.handoff_offered = False


@dataclass
class Delivery:
    id: int
    lead_id: int | None
    draft_id: str | None
    details: dict[str, str]
    status: str

    @property
    def reference(self) -> str:
        return f"№{self.id}"


class Store:
    def __init__(self) -> None:
        path = os.getenv("BOT_DB_PATH", "sales_bot.sqlite3").strip()
        self.path = str(ROOT / path) if path and path != ":memory:" else path

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        try:
            with db:
                db.execute("""
                    CREATE TABLE IF NOT EXISTS conversations (
                        user_id INTEGER PRIMARY KEY,
                        state TEXT NOT NULL
                    )
                """)
                db.execute("""
                    CREATE TABLE IF NOT EXISTS deliveries (
                        id INTEGER PRIMARY KEY,
                        user_id INTEGER NOT NULL,
                        lead_id INTEGER,
                        draft_id TEXT,
                        details TEXT NOT NULL,
                        status TEXT NOT NULL,
                        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    )
                """)
                db.execute("""
                    CREATE INDEX IF NOT EXISTS deliveries_by_user ON deliveries(user_id, id)
                """)
                db.execute("""
                    CREATE UNIQUE INDEX IF NOT EXISTS delivery_per_draft
                    ON deliveries(user_id, draft_id) WHERE draft_id IS NOT NULL
                """)
                db.execute("""
                    CREATE TABLE IF NOT EXISTS delivery_messages (
                        user_id INTEGER NOT NULL,
                        message_id INTEGER NOT NULL,
                        PRIMARY KEY (user_id, message_id)
                    )
                """)
                yield db
        finally:
            db.close()

    def load(self, user_id: int) -> Conversation:
        with self.connect() as db:
            row = db.execute("SELECT state FROM conversations WHERE user_id = ?", (user_id,)).fetchone()
            if row is None:
                return Conversation()
            data = json.loads(row["state"])
            cutoff = data.pop("delivery_cutoff", 0)
            if pending := data.get("pending_delivery"):
                if pending.pop("lead_id", None) is not None:
                    data["pending_delivery"] = None
                else:
                    data["pending_delivery"] = PendingDelivery(**pending)
            if "submitted_id" not in data and not (data.get("draft_id") or data.get("pending_delivery")):
                last_sent = db.execute(
                    "SELECT MAX(id) FROM deliveries WHERE user_id = ? AND id > ? "
                    "AND status = 'sent' AND lead_id IS NULL", (user_id, cutoff),
                ).fetchone()[0]
                if last_sent is not None:
                    data.update(submitted_id=last_sent, history=[])
            return Conversation(**data)

    @staticmethod
    def _save(db: sqlite3.Connection, user_id: int, state: Conversation) -> None:
        db.execute(
            """INSERT INTO conversations VALUES (?, ?)
               ON CONFLICT(user_id) DO UPDATE SET state = excluded.state""",
            (user_id, json.dumps(asdict(state), ensure_ascii=False)),
        )

    def save(self, user_id: int, state: Conversation) -> None:
        with self.connect() as db:
            self._save(db, user_id, state)

    @staticmethod
    def _delivery(row: sqlite3.Row) -> Delivery:
        return Delivery(row["id"], row["lead_id"], row["draft_id"], json.loads(row["details"]), row["status"])

    def draft_delivery(self, user_id: int, draft_id: str | None) -> Delivery | None:
        if draft_id is None:
            return None
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM deliveries WHERE user_id = ? AND draft_id = ?", (user_id, draft_id),
            ).fetchone()
            return self._delivery(row) if row else None

    def recent(
        self, user_id: int, reference: int | None, draft_id: str | None, *, after_id: int = 0,
    ) -> list[Delivery]:
        with self.connect() as db:
            rows = db.execute(
                """SELECT * FROM deliveries WHERE user_id = ? AND id > ? AND (
                       id = ? OR draft_id = ? OR id IN (
                           SELECT id FROM deliveries WHERE user_id = ? ORDER BY id DESC LIMIT 10
                       ) OR id IN (
                           SELECT id FROM deliveries WHERE user_id = ? AND lead_id IS NULL
                           ORDER BY id DESC LIMIT 10
                       )
                   ) ORDER BY id DESC""",
                (user_id, after_id, reference, draft_id, user_id, user_id),
            ).fetchall()
            return [self._delivery(row) for row in rows]

    def seen(self, user_id: int, message_id: int) -> bool:
        with self.connect() as db:
            return db.execute(
                "SELECT 1 FROM delivery_messages WHERE user_id = ? AND message_id = ?",
                (user_id, message_id),
            ).fetchone() is not None

    def prepare(
        self, user_id: int, message_id: int, state: Conversation,
        details: dict[str, str], *, lead_id: int | None = None,
        draft_id: str | None = None, retry: Delivery | None = None,
    ) -> Delivery | None:
        with self.connect() as db:
            claimed = db.execute(
                "INSERT OR IGNORE INTO delivery_messages VALUES (?, ?)", (user_id, message_id),
            )
            if not claimed.rowcount:
                return None

            snapshot = json.dumps(details, ensure_ascii=False)
            if retry:
                updated = db.execute(
                    "UPDATE deliveries SET status = 'sending', details = ? "
                    "WHERE id = ? AND user_id = ? AND status = 'failed'",
                    (snapshot, retry.id, user_id),
                )
                if not updated.rowcount:
                    return None
                delivery_id = retry.id
            else:
                cursor = db.execute(
                    """INSERT OR IGNORE INTO deliveries (user_id, lead_id, draft_id, details, status)
                       VALUES (?, ?, ?, ?, 'sending')""",
                    (user_id, lead_id, draft_id, snapshot),
                )
                if not cursor.rowcount:
                    return None
                delivery_id = cursor.lastrowid

            self._save(db, user_id, state)
            return Delivery(delivery_id, lead_id, draft_id, details.copy(), "sending")

    def finish(self, user_id: int, delivery: Delivery, status: str, state: Conversation) -> None:
        with self.connect() as db:
            db.execute(
                "UPDATE deliveries SET status = ? WHERE id = ? AND user_id = ?",
                (status, delivery.id, user_id),
            )
            self._save(db, user_id, state)
