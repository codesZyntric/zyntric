def __getattr__(name: str):
    if name == "process_chat_request":
        from core.orchestrator import process_chat_request

        return process_chat_request
    raise AttributeError(name)


__all__ = ["process_chat_request"]
