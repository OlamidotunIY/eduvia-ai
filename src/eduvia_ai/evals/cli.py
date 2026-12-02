import asyncio
import json
import sys

from eduvia_ai.agent.checkpointer import create_redis_checkpointer
from eduvia_ai.core.config import get_settings
from eduvia_ai.evals.runner import run_eval_suite


async def _main() -> int:
    settings = get_settings()
    checkpointer = await create_redis_checkpointer(settings)
    try:
        report = await run_eval_suite(settings=settings, checkpointer=checkpointer)
    finally:
        await checkpointer.__aexit__(None, None, None)

    print(json.dumps(report.model_dump(), indent=2))
    return 0 if report.passed_thresholds else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(_main()))
