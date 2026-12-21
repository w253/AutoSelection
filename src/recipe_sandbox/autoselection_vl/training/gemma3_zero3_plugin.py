import os
from functools import wraps

import transformers
from transformers.models.gemma3.modeling_gemma3 import (
    Gemma3PreTrainedModel,
    Gemma3TextScaledWordEmbedding,
)

if transformers.__version__ == "4.57.6":
    _initialize_missing_keys = Gemma3PreTrainedModel._initialize_missing_keys

    @wraps(_initialize_missing_keys)
    def _initialize_gemma_missing_keys(self, missing_keys, is_quantized):
        for embedding in self.modules():
            if isinstance(embedding, Gemma3TextScaledWordEmbedding) and hasattr(
                embedding.weight, "ds_id"
            ):
                embedding.embed_scale._is_hf_initialized = True
                if os.environ.get("RANK", "0") == "0":
                    print(
                        "[AutoSelection-VL][Gemma3] ZeRO-3 embedding scale initialized", flush=True
                    )
        return _initialize_missing_keys(self, missing_keys, is_quantized)

    Gemma3PreTrainedModel._initialize_missing_keys = _initialize_gemma_missing_keys
