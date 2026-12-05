# Prompts used for the clean Transformer experiment

Model: `gemini-3.5-flash-lite`
Temperature: `0.15`
All systems use the same provider configuration, model, and temperature.

## single_prompt
No retrieval and no paper body. The only paper information in the prompt is the verified title.
```text
Implement a runnable PyTorch model for the research paper titled “Attention Is All You Need”. Use your knowledge of the paper title only; no paper text or retrieved context is provided. Output only one Python code block containing a single runnable file with a main nn.Module.
```

## rag_only
Retrieve top-8 chunks from this paper in a session-local FAISS index. No guardrail. One prompt is sent.
```text
You are an expert ML engineer. Write one runnable PyTorch file for the paper titled “Attention Is All You Need”. Use only the retrieved context below; there is no guardrail or specification validation. Return only one ```python code block.

Retrieved top-8 chunks:
[Retrieved chunk 1]
...

[Retrieved chunk 8]
...

Task: Extract all core architectural specifications, mathematical equations, constraint rules, and dataset definitions required for a complete reproduction of this paper, and generate a functional Python implementation.
```

## sentra
The full path invokes EvidenceGuardrail, ResearchAgent, and CodeAgent. Every exact prompt string passed to the configured LLM callable is appended below as it is issued.

### Actual prompt: single_prompt — request 2

```text
Implement a runnable PyTorch model for the research paper titled “Attention Is All You Need”. Use your knowledge of the paper title only; no paper text or retrieved context is provided. Output only one Python code block containing a single runnable file with a main nn.Module.
```

> Log note: the captured actual prompt section was labeled request 2 due to a display-only off-by-one. The request id recorded in ../logs/llm_calls.jsonl is 1. The runner has been corrected for subsequent prompts.

### Actual prompt: single_prompt — request 11

```text
Implement a runnable PyTorch model for the research paper titled “Attention Is All You Need”. Use your knowledge of the paper title only; no paper text or retrieved context is provided. Output only one Python code block containing a single runnable file with a main nn.Module.
```

### Actual prompt: single_prompt — request 12

```text
Implement a runnable PyTorch model for the research paper titled “Attention Is All You Need”. Use your knowledge of the paper title only; no paper text or retrieved context is provided. Output only one Python code block containing a single runnable file with a main nn.Module.
```

### Actual prompt: single_prompt — request 13

```text
Implement a runnable PyTorch model for the research paper titled “Attention Is All You Need”. Use your knowledge of the paper title only; no paper text or retrieved context is provided. Output only one Python code block containing a single runnable file with a main nn.Module.
```

### Actual prompt: single_prompt — request 14

```text
Implement a runnable PyTorch model for the research paper titled “Attention Is All You Need”. Use your knowledge of the paper title only; no paper text or retrieved context is provided. Output only one Python code block containing a single runnable file with a main nn.Module.
```
