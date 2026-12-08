from dataclasses import dataclass
from typing import Any

from elasticsearch import AsyncElasticsearch
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from redis.asyncio import Redis

from eduvia_ai.agent.checkpointer import create_redis_checkpointer
from eduvia_ai.agent.graph import build_eduvia_agent_graph
from eduvia_ai.agent.runner import AgentRunner
from eduvia_ai.core.config import Settings
from eduvia_ai.core.metrics import MetricsCollector
from eduvia_ai.integrations.nestjs_client import NestJsInternalClient
from eduvia_ai.integrations.replay_store import RedisReplayStore, ReplayStoreProtocol
from eduvia_ai.integrations.service_auth import ServiceAuthManager
from eduvia_ai.integrations.teacher_context import TeacherContextVerifier
from eduvia_ai.math import GraphAnalyzer, MathSolveRequest, StrokeHmerRecognizer, SymPySolver
from eduvia_ai.math.schemas import GraphAnalysisRequest
from eduvia_ai.models.catalog import ModelCatalog
from eduvia_ai.models.factory import ModelFactory
from eduvia_ai.rag import (
    DeterministicHashEmbeddings,
    ElasticsearchKnowledgeStore,
    InMemoryKnowledgeStore,
    KnowledgeService,
    KnowledgeStoreProtocol,
    get_verified_eduvia_baseline_docs,
)
from eduvia_ai.tools.local import build_knowledge_search_tool, build_math_tools
from eduvia_ai.voice import (
    DictateService,
    LlmTranscriptRefiner,
    SpeechToTextProtocol,
    TextToSpeechProtocol,
    VoiceStreamSession,
    VoiceTurnService,
    build_stt_provider,
    build_tts_provider,
)


@dataclass
class AppRuntime:
    """Slim runtime container holding live clients, Redis checkpointer, and compiled LangGraph."""

    settings: Settings
    service_auth: ServiceAuthManager
    teacher_context_verifier: TeacherContextVerifier
    nestjs_client: NestJsInternalClient
    model_catalog: ModelCatalog
    model_factory: ModelFactory
    embeddings: DeterministicHashEmbeddings
    knowledge: KnowledgeService
    math_solver: SymPySolver
    graph_analyzer: GraphAnalyzer
    stroke_recognizer: StrokeHmerRecognizer
    stt_provider: SpeechToTextProtocol
    tts_provider: TextToSpeechProtocol
    checkpointer: BaseCheckpointSaver[Any]
    agent_runner: AgentRunner
    voice_turn: VoiceTurnService
    voice_stream: VoiceStreamSession
    dictate: DictateService
    metrics: MetricsCollector
    redis_client: Redis | None = None
    elasticsearch_client: AsyncElasticsearch | None = None

    @classmethod
    async def build(
        cls,
        settings: Settings,
        *,
        redis_client: Redis | None = None,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        replay_store: ReplayStoreProtocol | None = None,
        knowledge_store: KnowledgeStoreProtocol | None = None,
        override_model: BaseChatModel | None = None,
    ) -> "AppRuntime":
        live_redis = redis_client or Redis.from_url(settings.redis_url, decode_responses=True)
        await live_redis.ping()

        live_checkpointer = checkpointer or await create_redis_checkpointer(settings)
        live_replay = replay_store or RedisReplayStore(live_redis)

        service_auth = ServiceAuthManager(settings, replay_store=live_replay)
        teacher_verifier = TeacherContextVerifier(settings)
        nestjs_client = NestJsInternalClient(settings=settings, auth_manager=service_auth)

        # In development/test mode, strictly restrict to free models even for subscribed orgs.
        effective_allow_paid_models = (
            settings.allow_paid_models and settings.is_production_like
        )
        model_catalog = ModelCatalog.from_file(
            settings.model_registry_path,
            allow_paid_models=effective_allow_paid_models,
        )
        model_factory = ModelFactory(settings)

        embeddings = DeterministicHashEmbeddings()
        store: KnowledgeStoreProtocol = knowledge_store or InMemoryKnowledgeStore()
        knowledge = KnowledgeService(store=store, embeddings=embeddings)

        math_solver = SymPySolver()
        graph_analyzer = GraphAnalyzer()
        stroke_recognizer = StrokeHmerRecognizer(
        settings=settings,
        model_catalog=model_catalog,
        model_factory=model_factory,
    )

        def _local_tools(org_id: str) -> list[BaseTool]:
            return [
                build_knowledge_search_tool(retrieve_fn=knowledge.retrieve, org_id=org_id),
                *build_math_tools(
                    solve_fn=lambda expr, var: math_solver.solve(
                        MathSolveRequest(expression=expr, variable=var)
                    ),
                    analyze_graph_fn=lambda expr, x_min, x_max: graph_analyzer.analyze(
                        GraphAnalysisRequest(expression=expr, x_min=x_min, x_max=x_max)
                    ),
                ),
            ]

        graph = build_eduvia_agent_graph(
            settings=settings,
            model_catalog=model_catalog,
            model_factory=model_factory,
            checkpointer=live_checkpointer,
            nestjs_client=nestjs_client,
            retrieve_knowledge_fn=knowledge.retrieve,
            local_tools_factory=_local_tools,
            override_model=override_model,
        )
        agent_runner = AgentRunner(graph=graph)

        stt_provider = build_stt_provider(settings)
        tts_provider = build_tts_provider(settings)
        voice_turn = VoiceTurnService(
            stt_provider=stt_provider,
            tts_provider=tts_provider,
            agent_runner=agent_runner,
        )
        voice_stream = VoiceStreamSession(
            stt_provider=stt_provider,
            tts_provider=tts_provider,
            agent_runner=agent_runner,
        )
        transcript_refiner = LlmTranscriptRefiner(
            model_catalog=model_catalog,
            model_factory=model_factory,
        )
        dictate = DictateService(
            stt_provider=stt_provider,
            transcript_refiner=transcript_refiner,
        )
        metrics = MetricsCollector()

        return cls(
            settings=settings,
            service_auth=service_auth,
            teacher_context_verifier=teacher_verifier,
            nestjs_client=nestjs_client,
            model_catalog=model_catalog,
            model_factory=model_factory,
            embeddings=embeddings,
            knowledge=knowledge,
            math_solver=math_solver,
            graph_analyzer=graph_analyzer,
            stroke_recognizer=stroke_recognizer,
            stt_provider=stt_provider,
            tts_provider=tts_provider,
            checkpointer=live_checkpointer,
            agent_runner=agent_runner,
            voice_turn=voice_turn,
            voice_stream=voice_stream,
            dictate=dictate,
            metrics=metrics,
            redis_client=live_redis,
        )

    async def attach_elasticsearch(self, es_client: AsyncElasticsearch) -> None:
        self.elasticsearch_client = es_client
        es_store = ElasticsearchKnowledgeStore(client=es_client)
        await es_store.ensure_index(vector_dimensions=self.embeddings.dimensions)
        self.knowledge.set_store(es_store)

    async def seed_baseline_knowledge(self) -> None:
        for doc in get_verified_eduvia_baseline_docs():
            await self.knowledge.ingest(doc)

    async def aclose(self) -> None:
        await self.nestjs_client.aclose()
        if hasattr(self.checkpointer, "aclose"):
            await self.checkpointer.aclose()
        if self.redis_client is not None:
            await self.redis_client.aclose()
        if self.elasticsearch_client is not None:
            await self.elasticsearch_client.close()
