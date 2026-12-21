from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple


@dataclass(frozen=True)
class MetricConversation:
    sample_id: str
    messages: Tuple[Dict[str, str], ...]
    images: Tuple[str, ...]
    answers: Tuple[str, ...]


def _sample_id(record: Mapping[str, Any], location: str) -> str:
    value = record.get("id")
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError("{}: invalid sample ID".format(location))
    return value


def _messages(record: Mapping[str, Any], location: str) -> list[Dict[str, str]]:
    raw_messages = record.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("{}: expected messages".format(location))
    result = []
    for position, raw in enumerate(raw_messages):
        if not isinstance(raw, Mapping) or set(raw) != {"role", "content"}:
            raise ValueError("{}: invalid message keys at {}".format(location, position))
        role = raw.get("role")
        content = raw.get("content")
        if role not in {"system", "user", "assistant"}:
            raise ValueError("{}: invalid role at {}".format(location, position))
        if not isinstance(content, str) or not content.strip():
            raise ValueError("{}: invalid content at {}".format(location, position))
        if "<|im_start|>" in content or "<|im_end|>" in content:
            raise ValueError("{}: control token at {}".format(location, position))
        result.append({"role": role, "content": content})
    return result


def _images(record: Mapping[str, Any], location: str) -> Tuple[str, ...]:
    raw_images = record.get("images")
    if not isinstance(raw_images, list) or not raw_images:
        raise ValueError("{}: missing images".format(location))
    result = []
    for position, raw_path in enumerate(raw_images):
        path = Path(str(raw_path)).resolve()
        if not path.is_file():
            raise FileNotFoundError("{}: missing image {} at {}".format(location, position, path))
        key = str(path)
        result.append(key)
    return tuple(result)


def training_metric_conversation(record: Mapping[str, Any]) -> MetricConversation:
    """Align image placeholders, dialogue turns and supervised answers."""
    sample_id = _sample_id(record, "pool")
    messages = _messages(record, "pool {}".format(sample_id))
    answers = [item["content"] for item in messages if item["role"] == "assistant"]
    if messages[-1]["role"] == "user":
        solution = record.get("solution")
        if not isinstance(solution, str) or not solution.strip():
            raise ValueError("{}: missing answer".format(sample_id))
        answer = solution
        messages.append({"role": "assistant", "content": answer})
        answers.append(answer)
    images = _images(record, "pool {}".format(sample_id))
    image_placeholders = sum((message["content"].count("<image>") for message in messages))
    if image_placeholders != len(images):
        raise ValueError(
            "{}: {} placeholders for {} images".format(sample_id, image_placeholders, len(images))
        )
    if any(
        ("<image>" in message["content"] for message in messages if message["role"] == "assistant")
    ):
        raise ValueError("{}: image in assistant answer".format(sample_id))
    return MetricConversation(
        sample_id=sample_id, messages=tuple(messages), images=images, answers=tuple(answers)
    )


def qwen_dialog(conversation: MetricConversation) -> list[Dict[str, Any]]:
    dialog: list[Dict[str, Any]] = []
    image_position = 0
    for message in conversation.messages:
        content = []
        parts = message["content"].split("<image>")
        for part_position, part in enumerate(parts):
            if part_position:
                if image_position >= len(conversation.images):
                    raise ValueError("Extra image placeholder")
                content.append({"type": "image"})
                image_position += 1
            if part:
                content.append({"type": "text", "text": part})
        dialog.append({"role": message["role"], "content": content})
    if image_position != len(conversation.images):
        raise ValueError("Unused image")
    return dialog


def answer_only_conversation(answer: str, position: int) -> MetricConversation:
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Empty answer")
    if isinstance(position, bool) or not isinstance(position, int) or position < 0:
        raise ValueError("Invalid answer index")
    return MetricConversation(
        sample_id="answer-only-{}".format(position),
        messages=({"role": "assistant", "content": answer},),
        images=(),
        answers=(answer,),
    )
