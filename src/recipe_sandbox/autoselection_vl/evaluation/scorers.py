from typing import Any


def _response_text(response: Any) -> str:
    try:
        return str(response.choices[0].message.content)
    except (AttributeError, IndexError, TypeError):
        pass
    if isinstance(response, dict):
        choices = response.get("choices") or []
        if choices:
            choice = choices[0]
            if isinstance(choice, dict):
                message = choice.get("message") or {}
                if isinstance(message, dict) and message.get("content") is not None:
                    return str(message["content"])
                if choice.get("text") is not None:
                    return str(choice["text"])
    raise ValueError("Missing response text")
