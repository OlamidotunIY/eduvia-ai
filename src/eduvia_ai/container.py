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
from eduvia_ai.modules.knowledge.application.use_cases import (
    DeleteKnowledgeDocumentUseCase,
    IngestKnowledgeDocumentUseCase,
    RetrieveKnowledgeContextUseCase,
)
from eduvia_ai.modules.knowledge.domain.ports import EmbeddingPort, KnowledgeStorePort
from eduvia_ai.modules.knowledge.infrastructure.elasticsearch import (
    ElasticsearchKnowledgeStore,
    InMemoryKnowledgeStore,
)
from eduvia_ai.modules.knowledge.infrastructure.embeddings import (
    DeterministicHashEmbeddingAdapter,
)
from eduvia_ai.modules.knowledge.infrastructure.seed import (
    get_verified_eduvia_baseline_docs,
)
from eduvia_ai.modules.mathematics.application.use_cases import (
    AnalyzeGraphExpressionUseCase,
    RecognizeMathStrokesUseCase,
    SolveMathExpressionUseCase,
)
from eduvia_ai.modules.voice.application.use_cases import (
    DictateStreamUseCase,
    RunVoiceTurnUseCase,
    StreamVoiceSessionUseCase,
)
from eduvia_ai.modules.voice.domain.ports import SpeechToTextPort, TextToSpeechPort
from eduvia_ai.modules.voice.infrastructure.providers import (
    build_stt_provider,
    build_tts_provider,
)
from eduvia_ai.shared.infrastructure.clients import NestJsInternalClient
from eduvia_ai.shared.infrastructure.config import Settings
from eduvia_ai.shared.infrastructure.llm import TieredLLMRouter, build_llm_router
from eduvia_ai.shared.infrastructure.observability import MetricsCollector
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
    embedder: EmbeddingPort
    knowledge_store: KnowledgeStorePort
    ingest_knowledge_document: IngestKnowledgeDocumentUseCase
    delete_knowledge_document: DeleteKnowledgeDocumentUseCase
    retrieve_knowledge_context: RetrieveKnowledgeContextUseCase
    stt_provider: SpeechToTextPort
    tts_provider: TextToSpeechPort
    run_agent_turn: RunAgentTurnUseCase
    stream_agent_turn: StreamAgentTurnUseCase
    run_voice_turn: RunVoiceTurnUseCase
    stream_voice_session: StreamVoiceSessionUseCase
    dictate_stream: DictateStreamUseCase
    recognize_math_strokes: RecognizeMathStrokesUseCase
    solve_math_expression: SolveMathExpressionUseCase
    analyze_graph_expression: AnalyzeGraphExpressionUseCase
    metrics: MetricsCollector
    redis_client: Redis | None = None
    elasticsearch_client: AsyncElasticsearch | None = None

    @classmethod
    def build(
        cls,
        settings: Settings,
        *,
        knowledge_store: KnowledgeStorePort | None = None,
    ) -> "AppContainer":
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

        embedder: EmbeddingPort = DeterministicHashEmbeddingAdapter()
        store: KnowledgeStorePort = knowledge_store or InMemoryKnowledgeStore()
        ingest_knowledge = IngestKnowledgeDocumentUseCase(store=store, embedder=embedder)
        delete_knowledge = DeleteKnowledgeDocumentUseCase(store=store)
        retrieve_knowledge = RetrieveKnowledgeContextUseCase(store=store, embedder=embedder)

        run_agent_turn = RunAgentTurnUseCase(
            llm_provider=llm_router,
            prompt_builder=EduviaTeacherPromptBuilder(),
            scope_policy=scope_policy,
            intent_classifier=intent_classifier,
            difficulty_evaluator=difficulty_evaluator,
            context_builder=context_builder,
            tool_registry=tool_registry,
            summarizer=summarizer,
            knowledge_retriever=retrieve_knowledge,
            default_budget=TurnBudget(
                max_steps=settings.agent_max_steps,
                max_tool_calls=settings.agent_max_tool_calls,
                max_duration_seconds=settings.agent_max_duration_seconds,
                max_tokens_per_turn=settings.agent_max_tokens_per_turn,
            ),
        )
        stream_agent_turn = StreamAgentTurnUseCase(run_agent_turn=run_agent_turn)
        stt_provider = build_stt_provider(settings)
        tts_provider = build_tts_provider(settings)
        run_voice_turn = RunVoiceTurnUseCase(
            stt_provider=stt_provider,
            tts_provider=tts_provider,
            run_agent_turn=run_agent_turn,
        )
        stream_voice_session = StreamVoiceSessionUseCase(
            stt_provider=stt_provider,
            tts_provider=tts_provider,
            stream_agent_turn=stream_agent_turn,
        )
        dictate_stream = DictateStreamUseCase(
            stt_provider=stt_provider,
            llm_provider=llm_router,
            repair_interim=False,
        )
        recognize_math_strokes = RecognizeMathStrokesUseCase()
        solve_math_expression = SolveMathExpressionUseCase()
        analyze_graph_expression = AnalyzeGraphExpressionUseCase()
        metrics = MetricsCollector()
        return cls(
            settings=settings,
            service_auth=service_auth,
            teacher_context_verifier=teacher_context_verifier,
            llm_router=llm_router,
            nestjs_client=nestjs_client,
            embedder=embedder,
            knowledge_store=store,
            ingest_knowledge_document=ingest_knowledge,
            delete_knowledge_document=delete_knowledge,
            retrieve_knowledge_context=retrieve_knowledge,
            stt_provider=stt_provider,
            tts_provider=tts_provider,
            run_agent_turn=run_agent_turn,
            stream_agent_turn=stream_agent_turn,
            run_voice_turn=run_voice_turn,
            stream_voice_session=stream_voice_session,
            dictate_stream=dictate_stream,
            recognize_math_strokes=recognize_math_strokes,
            solve_math_expression=solve_math_expression,
            analyze_graph_expression=analyze_graph_expression,
            metrics=metrics,
        )

    async def attach_elasticsearch(self, es_client: AsyncElasticsearch) -> None:
        self.elasticsearch_client = es_client
        es_store = ElasticsearchKnowledgeStore(client=es_client)
        await es_store.ensure_index(vector_dimensions=self.embedder.dimensions)
        self.knowledge_store = es_store
        self.ingest_knowledge_document = IngestKnowledgeDocumentUseCase(
            store=es_store,
            embedder=self.embedder,
        )
        self.delete_knowledge_document = DeleteKnowledgeDocumentUseCase(store=es_store)
        self.retrieve_knowledge_context = RetrieveKnowledgeContextUseCase(
            store=es_store,
            embedder=self.embedder,
        )
        self.run_agent_turn.set_knowledge_retriever(self.retrieve_knowledge_context)

    async def seed_baseline_knowledge(self) -> None:
        for doc in get_verified_eduvia_baseline_docs():
            await self.ingest_knowledge_document.execute(doc)
