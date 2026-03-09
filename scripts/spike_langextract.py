#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Spike script to probe the langextract API shape.

DO NOT commit to production — exploration only.

Usage:
    source ~/.omnibase/.env
    uv run python scripts/spike_langextract.py
"""
from __future__ import annotations

import asyncio
import inspect
import json
import os

TEXT = """
class HandlerKreuzbergParse:
    \"\"\"Parses documents via kreuzberg HTTP service.\"\"\"
    def process_event(self, event): ...

# See OMN-1234 for context. PR #99 fixed this.
CONCEPT = "document ingestion"
"""


async def main() -> None:
    try:
        import langextract as lx  # type: ignore[import-untyped]

        version = getattr(lx, "__version__", "unknown")
        print(f"langextract version: {version}")
        print("Available attributes:", [x for x in dir(lx) if not x.startswith("_")])

        if hasattr(lx, "extract"):
            sig = inspect.signature(lx.extract)
            print(f"extract signature: {sig}")
            is_async = inspect.iscoroutinefunction(lx.extract)
            print(f"extract is async: {is_async}")

        model_url = os.environ.get("LLM_DEEPSEEK_R1_URL", "")
        print(f"model_url: {model_url!r}")

        result = lx.extract(
            text_or_documents=[TEXT],
            prompt_description=(
                "Extract: Python classes/functions (CODE_ENTITY), "
                "key concepts (CONCEPT), relationships (RELATIONSHIP), "
                "ticket/PR/SHA references (TICKET_REF). "
                "For each, provide entity_type, text, and char offsets."
            ),
            examples=[],
            model_id="deepseek-r1",
            model_url=model_url,
            api_key="none",
        )
        print(f"\nresult type: {type(result)}")
        print(f"result repr: {repr(result)[:1000]}")

        if result:
            items = list(result) if hasattr(result, "__iter__") else [result]
            print(f"\nNumber of items: {len(items)}")
            for i, item in enumerate(items[:3]):
                print(f"\nItem {i} type: {type(item)}")
                print(f"Item {i} attrs: {[x for x in dir(item) if not x.startswith('_')]}")
                if hasattr(item, "__dict__"):
                    print(f"Item {i} __dict__: {item.__dict__}")
                if hasattr(item, "model_fields"):
                    print(f"Item {i} model_fields: {list(item.model_fields.keys())}")

        try:
            print("\nJSON dump:")
            print(json.dumps(result, indent=2, default=str))
        except Exception as e:
            print(f"JSON dump failed: {e}")

        # Test with empty doc
        print("\n--- Empty doc test ---")
        empty_result = lx.extract(
            text_or_documents=[""],
            prompt_description="Extract entities",
            examples=[],
            model_id="deepseek-r1",
            model_url=model_url,
            api_key="none",
        )
        print(f"Empty result: {repr(empty_result)[:200]}")

    except Exception as e:
        print(f"Error: {e}")
        import traceback

        traceback.print_exc()


asyncio.run(main())
