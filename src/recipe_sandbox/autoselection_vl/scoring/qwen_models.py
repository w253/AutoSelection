def use_tokenizer_template(processor):
    if not processor.chat_template:
        processor.chat_template = processor.tokenizer.chat_template
    if not processor.chat_template:
        raise ValueError("Qwen3.5 checkpoint is missing its native chat template")


def conditional_generation_class(family):
    if family == "llava":
        from transformers import LlavaForConditionalGeneration

        return LlavaForConditionalGeneration
    if family == "qwen3_5":
        try:
            from transformers import Qwen3_5ForConditionalGeneration
        except ImportError as exc:
            raise ImportError(
                "Select a Transformers build with Qwen3_5ForConditionalGeneration for this model"
            ) from exc

        return Qwen3_5ForConditionalGeneration
    if family in ("qwen2_5_vl", "qwen2_5_vl_text"):
        from transformers import Qwen2_5_VLForConditionalGeneration

        return Qwen2_5_VLForConditionalGeneration
    raise ValueError(f"Unsupported processor-based VLM architecture: {family}")
