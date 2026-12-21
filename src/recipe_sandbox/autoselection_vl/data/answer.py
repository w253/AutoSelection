def answer(row):
    """Return the supervised answer without imposing a grading policy."""
    messages = row["messages"]
    if messages and messages[-1]["role"] == "assistant":
        return messages[-1]["content"]
    return row.get("solution")
