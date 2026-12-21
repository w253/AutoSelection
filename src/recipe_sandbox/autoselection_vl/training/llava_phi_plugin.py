from recipe_sandbox.autoselection_vl.scoring.llava_phi import SWIFT_TEMPLATE, processor_options
from swift.template import register_template
from swift.template.base import MaxLengthError
from swift.template.templates.llava import LlavaHfTemplate
from swift.template.templates.microsoft import Phi3TemplateMeta


class LlavaPhiTemplate(LlavaHfTemplate):
    placeholder_tokens = ["<image>"]

    def init_env_args(self):
        super().init_env_args()
        for key, value in processor_options(self.config).items():
            setattr(self.processor, key, value)

    def replace_tag(self, media_type, index, inputs):
        if media_type != "image":
            raise ValueError("Expected an image")
        return ["<image>"]

    @property
    def image_sequence_length(self):
        size = self.config.vision_config.image_size
        return (size // self.processor.patch_size) ** 2

    def expanded_vllm_length(self, encoded):
        return len(encoded["input_ids"]) + len(encoded.get("images", [])) * (
            self.image_sequence_length - 1
        )

    def _encode_truncated(self, inputs):
        encoded = super()._encode_truncated(inputs)
        if (
            self.mode == "transformers"
            and len(encoded["input_ids"]) >= self.config.text_config.max_position_embeddings
        ):
            raise MaxLengthError(
                f"LLaVA prompt leaves no generation space within {self.config.text_config.max_position_embeddings} tokens"
            )
        if (
            self.mode == "vllm"
            and self.expanded_vllm_length(encoded)
            >= self.config.text_config.max_position_embeddings
        ):
            raise MaxLengthError(
                f"LLaVA prompt leaves no generation space within {self.config.text_config.max_position_embeddings} tokens"
            )
        return encoded


register_template(Phi3TemplateMeta(SWIFT_TEMPLATE, template_cls=LlavaPhiTemplate), exist_ok=True)
