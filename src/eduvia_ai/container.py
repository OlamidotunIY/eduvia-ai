from dataclasses import dataclass

from elasticsearch import AsyncElasticsearch
from redis.asyncio import Redis

from eduvia_ai.modules.agent.application.use_cases import (
    RunAgentTurnUseCase,
    StreamAgentTurnUseCase,
)
from eduvia_ai.modules.agent.domain.models import TurnBudget
from eduvia_ai.modules.agent.domain.policies import (
    ArgumentSanitizer,
    IntentClassifier,
    PromptDifficultyEvaluator,
    ScopePolicy,
)
from eduvia_ai.modules.agent.infrastructure.context import BackendContextBuilder
from eduvia_ai.modules.agent.infrastructure.memory import RollingConversationSummarizer
from eduvia_ai.modules.agent.infrastructure.prompts import EduviaTeacherPromptBuilder
from eduvia_ai.modules.agent.infrastructure.tools import BackendToolRegistry
from eduvia_ai.shared.infrastructure.clients import NestJsInternalClient
from eduvia_ai.shared.infrastructure.config import Settings
from eduvia_ai.shared.infrastructure.llm import TieredLLMRouter, build_llm_router
from eduvia_ai.shared.infrastructure.security import (
    InMemoryReplayStore,
    ServiceAuthManager,
    TeacherContextVerifier,
)


@dataclass
class AppContainer:
    """Top-level composition root wiring shared infrastructure ports and capability modules."""

    settings: Settings
    service_auth: ServiceAuthManager
    teacher_context_verifier: TeacherContextVerifier
    llm_router: TieredLLMRouter
    nestjs_client: NestJsInternalClient
    run_agent_turn: RunAgentTurnUseCase
    stream_agent_turn: StreamAgentTurnUseCase
    redis_client: Redis | None = None
    elasticsearch_client: AsyncElasticsearch | None = None

    @classmethod
    def build(cls, settings: Settings) -> "AppContainer":
        service_auth = ServiceAuthManager(settings, replay_store=InMemoryReplayStore())
        teacher_context_verifier = TeacherContextVerifier(settings)
        llm_router = build_llm_router(settings)
        nestjs_client = NestJsInternalClient(settings=settings, auth_manager=service_auth)
        scope_policy = ScopePolicy()
        intent_classifier = IntentClassifier(scope_policy)
        difficulty_evaluator = PromptDifficultyEvaluator()
        context_builder = BackendContextBuilder(backend_port=nestjs_client)
        tool_registry = BackendToolRegistry(
            backend_port=nestjs_client,
            argument_sanitizer=ArgumentSanitizer(),
            read_only=False,
        )
        summarizer = RollingConversationSummarizer()

        run_agent_turn = RunAgentTurnUseCase(
            llm_provider=llm_router,
            prompt_builder=EduviaTeacherPromptBuilder(),
            scope_policy=scope_policy,
            intent_classifier=intent_classifier,
            difficulty_evaluator=difficulty_evaluator,
            context_builder=context_builder,
            tool_registry=tool_registry,
            summarizer=summarizer,
            default_budget=TurnBudget(
                max_steps=settings.agent_max_steps,
                max_tool_calls=settings.agent_max_tool_calls,
                max_duration_seconds=settings.agent_max_duration_seconds,
                max_tokens_per_turn=settings.agent_max_tokens_per_turn,
            ),
        )
        stream_agent_turn = StreamAgentTurnUseCase(run_agent_turn=run_agent_turn)
        return cls(
            settings=settings,
            service_auth=service_auth,
            teacher_context_verifier=teacher_context_verifier,
            llm_router=llm_router,
            nestjs_client=nestjs_client,
            run_agent_turn=run_agent_turn,
            stream_agent_turn=stream_agent_turn,
        )
