import asyncio
import json
import sys

from eduvia_ai.modules.evals.application.use_cases.run_eval_suite import RunEvalSuiteUseCase


async def _run_async() -> int:
    report = await RunEvalSuiteUseCase().execute()
    print(json.dumps(report.model_dump(mode="json"), indent=2))
    return 0 if report.passed_thresholds else 1


def main() -> None:
    exit_code = asyncio.run(_run_async())
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
