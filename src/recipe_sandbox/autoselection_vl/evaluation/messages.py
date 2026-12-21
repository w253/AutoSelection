def vlm_text_input(record, params):
    prompt = "\n".join(("<image>" for _ in record["images"])) + "\n\n" + record["text_input"]
    return {"messages": [{"role": "user", "content": prompt}], "images": list(record["images"])}
