# LangExtract Spike Results

**Date**: 2026-03-09
**Author**: Auto-generated during OMN-LANGEXTRACT implementation

## API Shape

### `lx.extract()` call

```python
from langextract.providers.openai import OpenAILanguageModel
from langextract import tokenizer as tk
import langextract as lx
import langextract.data as lx_data

lm = OpenAILanguageModel(
    model_id="mlx-community/DeepSeek-R1-Distill-Qwen-32B-4bit",  # actual vLLM model ID
    api_key="none",
    base_url=model_url + "/v1",
    format_type=lx_data.FormatType.YAML,  # REQUIRED: JSON fails with DeepSeek's <think> output
)
tokenizer = tk.RegexTokenizer()  # REQUIRED: avoids HuggingFace model downloads
doc = lx_data.Document(text=text, document_id="doc-0")  # REQUIRED: str input raises AttributeError

result = lx.extract(
    text_or_documents=[doc],
    prompt_description="...",
    examples=[...],
    model=lm,
    show_progress=False,
    tokenizer=tokenizer,
)
```

### Return type

`list[lx_data.AnnotatedDocument]` — one per input document.

Each `AnnotatedDocument.extractions` is a `list[lx_data.Extraction]`.

### `Extraction` fields

| Field | Type | Notes |
|-------|------|-------|
| `extraction_class` | `str` | e.g. `"CODE_ENTITY"`, `"TICKET_REF"` |
| `extraction_text` | `str` | The extracted text span |
| `char_interval` | `CharInterval \| None` | `CharInterval(start_pos=6, end_pos=27)` |
| `attributes` | `dict[str, str \| list[str]] \| None` | Optional metadata |
| `description` | `str \| None` | Optional description |

### `CharInterval` fields

| Field | Type |
|-------|------|
| `start_pos` | `int \| None` |
| `end_pos` | `int \| None` |

## Key Findings

1. **Result type**: `list[AnnotatedDocument]` — reliable across all runs tested
2. **Char offsets**: Present and accurate when using `RegexTokenizer`; `start_pos`/`end_pos` are `int | None`
3. **Empty doc**: Returns list with one `AnnotatedDocument` with empty `extractions`
4. **Examples required**: `lx.extract` raises `ValueError` if `examples=[]`; must provide at least one `ExampleData`
5. **Format**: YAML required for DeepSeek R1 (JSON format fails because DeepSeek outputs `<think>` blocks that break JSON parsing)
6. **Tokenizer**: Must pass `RegexTokenizer()` explicitly to avoid HuggingFace downloads for the tokenizer
7. **Model ID**: Must use exact vLLM model ID (e.g. `mlx-community/DeepSeek-R1-Distill-Qwen-32B-4bit`), not `deepseek-r1`
8. **Document objects**: Must pass `lx_data.Document` objects, not raw strings
9. **Sync API**: `lx.extract` is synchronous; use `asyncio.to_thread` to wrap

## Implementation Decisions

- `start_char`/`end_char` on `ModelEntityRecord` are `int | None` (offsets present but unreliable)
- Client wraps `lx.extract` in `asyncio.to_thread` for async compatibility
- `OpenAILanguageModel` with `FormatType.YAML` + `RegexTokenizer` for vLLM compatibility
- Config stores `model_id` as full vLLM model path (e.g. `mlx-community/DeepSeek-R1-Distill-Qwen-32B-4bit`)
