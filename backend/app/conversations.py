"""Persistent conversation history API for QUERYRA."""

from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.app.config import get_settings


class ConversationRecord(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    selected_document_ids: list[str] = Field(default_factory=list)
    messages: list[dict[str, Any]] = Field(default_factory=list)


class ConversationSaveRequest(BaseModel):
    title: str
    created_at: str | None = None
    selected_document_ids: list[str] = Field(default_factory=list)
    messages: list[dict[str, Any]] = Field(default_factory=list)


class ConversationStore:
    """Stores complete conversations in an atomic JSON file outside ChromaDB."""

    def __init__(self, persist_directory: str | Path | None = None) -> None:
        root = Path(persist_directory or get_settings().chroma_persist_directory)
        root.mkdir(parents=True, exist_ok=True)
        self._path = root / "conversations_registry.json"
        self._lock = Lock()

    def _load(self) -> dict[str, dict[str, Any]]:
        if not self._path.exists():
            return {}
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError("Conversation history could not be read.") from exc
        if not isinstance(data, dict):
            raise RuntimeError("Conversation history has an invalid format.")
        return data

    def _save(self, conversations: dict[str, dict[str, Any]]) -> None:
        temp_path = self._path.with_suffix(".tmp")
        temp_path.write_text(
            json.dumps(conversations, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temp_path.replace(self._path)

    def list(self) -> list[ConversationRecord]:
        with self._lock:
            records = [ConversationRecord(**item) for item in self._load().values()]
        records.sort(key=lambda item: item.updated_at, reverse=True)
        return records

    def get(self, conversation_id: str) -> ConversationRecord:
        with self._lock:
            raw = self._load().get(conversation_id)
        if raw is None:
            raise KeyError(conversation_id)
        return ConversationRecord(**raw)

    def save(
        self,
        conversation_id: str,
        payload: ConversationSaveRequest,
    ) -> ConversationRecord:
        with self._lock:
            conversations = self._load()
            previous = conversations.get(conversation_id)
            now = datetime.now(timezone.utc).isoformat()
            record = ConversationRecord(
                id=conversation_id,
                title=payload.title,
                created_at=(
                    previous.get("created_at")
                    if previous
                    else payload.created_at or now
                ),
                updated_at=now,
                selected_document_ids=list(dict.fromkeys(payload.selected_document_ids)),
                messages=payload.messages,
            )
            conversations[conversation_id] = record.model_dump()
            self._save(conversations)
            return record


_conversation_store: ConversationStore | None = None


def get_conversation_store() -> ConversationStore:
    global _conversation_store
    if _conversation_store is None:
        _conversation_store = ConversationStore()
    return _conversation_store


router = APIRouter(prefix="/api/conversations", tags=["Conversations"])


@router.get("", response_model=list[ConversationRecord])
def list_conversations() -> list[ConversationRecord]:
    return get_conversation_store().list()


@router.get("/{conversation_id}", response_model=ConversationRecord)
def get_conversation(conversation_id: str) -> ConversationRecord:
    try:
        return get_conversation_store().get(conversation_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Conversation was not found.") from exc


@router.put("/{conversation_id}", response_model=ConversationRecord)
def save_conversation(
    conversation_id: str,
    payload: ConversationSaveRequest,
) -> ConversationRecord:
    if not conversation_id.strip():
        raise HTTPException(status_code=400, detail="Conversation ID cannot be empty.")
    try:
        return get_conversation_store().save(conversation_id, payload)
    except (OSError, RuntimeError) as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Conversation could not be saved: {exc}",
        ) from exc