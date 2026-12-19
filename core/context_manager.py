from typing import Dict, List
from database.models import Message


def load_recent_context(conversation_id: str, limit: int = 8) -> Dict[str, object]:
    """
    Load recent conversation turns plus referenced PDF document IDs from citations
    for seamless conversational PDF memory across follow-up turns.
    """
    msgs: List[Message] = (
        Message.query.filter_by(conversation_id=conversation_id)
        .order_by(Message.created_at.desc())
        .limit(limit)
        .all()
    )
    msgs.reverse()

    history_texts = [m.content for m in msgs]
    history_pairs = [{"role": m.role, "content": m.content} for m in msgs]

    referenced_doc_ids: List[str] = []
    for m in msgs:
        for cit in m.citations or []:
            if isinstance(cit, dict) and cit.get("type") == "pdf" and cit.get("document_id"):
                did = str(cit["document_id"])
                if did not in referenced_doc_ids:
                    referenced_doc_ids.append(did)

    return {
        "history_texts": history_texts,
        "history_messages": history_pairs,
        "referenced_doc_ids": referenced_doc_ids,
    }
