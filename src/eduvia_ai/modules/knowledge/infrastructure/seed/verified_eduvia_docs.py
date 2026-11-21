from eduvia_ai.modules.knowledge.domain.models import KnowledgeDocumentInput


def get_verified_eduvia_baseline_docs() -> list[KnowledgeDocumentInput]:
    """Return canonical platform documentation grounded directly in Eduvia's backend rules."""
    return [
        KnowledgeDocumentInput(
            document_id="global-doc-assignments-board-first",
            org_id=None,
            scope="global",
            doc_type="platform_guide",
            title="How Assignments and Learning Boards Work in Eduvia",
            source_uri="eduvia-docs://guides/assignments-learning-boards",
            content=(
                "Eduvia uses a Board-First model for assignments and classwork.\n\n"
                "Every lesson has a LearningBoard with modes: teach, classwork, assignment, "
                "review, and locked. Teachers create or attach draft questions (isPublished=false) "
                "using QuestionMode.assignment or QuestionMode.classwork, and publish them with "
                "explicit teacher approval to open live assignment submissions."
            ),
            version=1,
        ),
        KnowledgeDocumentInput(
            document_id="global-doc-messaging-policy",
            org_id=None,
            scope="global",
            doc_type="business_rule",
            title="Eduvia Messaging Permissions and Teacher-Parent Separation Rule",
            source_uri="eduvia-docs://rules/messaging-parent-separation",
            content=(
                "On Eduvia, teachers can message students enrolled in classrooms they teach "
                "(student_teacher conversations) and post in classroom group threads "
                "(classroom_group).\n\n"
                "Teachers are strictly prohibited from initiating or messaging direct parent "
                "conversations (parent_admin). Only organization admins communicate directly "
                "through parent_admin threads."
            ),
            version=1,
        ),
        KnowledgeDocumentInput(
            document_id="global-doc-ai-dual-gate-approvals",
            org_id=None,
            scope="global",
            doc_type="platform_guide",
            title="Eduvia AI Dual-Gate Action Proposals and Teacher Delegation Policies",
            source_uri="eduvia-docs://guides/ai-dual-gate-approvals",
            content=(
                "By default, Eduvia AI state-changing actions operate in always_ask mode and "
                "create an AIActionProposal with a SHA-256 canonical arguments hash and 15-minute "
                "expiration.\n\n"
                "High-risk or irreversible actions—including close_classroom, remove_student, "
                "cancel_lesson, and publish_assignment—always require explicit confirmation "
                "even when a category delegation policy is set to pre_authorized."
            ),
            version=1,
        ),
        KnowledgeDocumentInput(
            document_id="global-doc-subscription-ai-quotas",
            org_id=None,
            scope="global",
            doc_type="business_rule",
            title="Organization Subscription Plans, AI Model Tiers, and Token Quotas",
            source_uri="eduvia-docs://rules/subscription-ai-quotas",
            content=(
                "AI token allocations in Eduvia belong to each organization based on its active "
                "subscription tier (free, starter, professional, enterprise) plus purchased "
                "AI token top-up packs.\n\n"
                "Prompts are automatically routed across LOW, MEDIUM, and HIGH model tiers "
                "by prompt difficulty within the organization's plan cap. Once tokens run out, "
                "organizations upgrade their subscription or purchase additional token packs."
            ),
            version=1,
        ),
    ]
