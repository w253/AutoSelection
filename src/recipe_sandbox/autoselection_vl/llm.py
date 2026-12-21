import os


class RecipeLLMClient:
    def __init__(self, options):
        from openai import OpenAI

        self.options = options
        self.client = OpenAI(
            api_key=os.environ[options["api_key_env"]],
            base_url=options["base_url"],
            max_retries=0,
            timeout=options["timeout_seconds"],
        )

    def converse(self, messages, tools):
        opts = self.options
        kwargs = {
            k: opts[k]
            for k in ("model", "temperature", "seed", "max_tokens", "top_p", "reasoning_effort")
            if opts.get(k) is not None
        }
        extra = {
            k: opts[k] for k in ("enable_thinking", "thinking_budget") if opts.get(k) is not None
        }
        if extra:
            kwargs["extra_body"] = extra
        reply = self.client.chat.completions.create(
            messages=messages, tools=tools, tool_choice="required", **kwargs
        )
        return reply.choices[0].message
