SWIFT_MODEL_TYPE = "llava1_5_hf"
SWIFT_TEMPLATE = "autoselection_vl_llava_phi3"

MESSAGE_END = "<|end|>"


def role_start(role):
    return f"<|{role}|>\n"


def render(turns, bos_token):
    return bos_token + "".join(
        (role_start(role) + content + MESSAGE_END + "\n" for role, content in turns)
    )


def processor_options(config):
    return dict(
        patch_size=config.vision_config.patch_size,
        vision_feature_select_strategy=config.vision_feature_select_strategy,
        num_additional_image_tokens=1,
    )


def load_processor(path, *, use_fast):
    from transformers import AutoConfig, AutoProcessor

    config = AutoConfig.from_pretrained(path)
    return AutoProcessor.from_pretrained(path, use_fast=use_fast, **processor_options(config))
