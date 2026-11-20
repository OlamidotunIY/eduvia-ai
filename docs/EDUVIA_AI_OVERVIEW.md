# Eduvia AI — System Overview

**Service:** `eduvia-ai` (Python 3.12 + FastAPI)  
**Authoritative Backend:** `eduvia-backend` (NestJS + TypeScript + Prisma/MySQL)  
**Initial User Scope:** Authenticated Organization Teachers (text and voice)

---

## 1. Mission & Product Scope

Eduvia AI is an operational teaching assistant embedded into Eduvia. It understands Eduvia's workflows, retrieves verified platform/organization documentation via RAG, reads authorized teacher workspace state from `eduvia-backend`, and proposes or executes domain operations on behalf of the authenticated teacher.

Both text chat and voice interactions invoke the exact same central Teacher AI Agent, authorization pipeline, delegation policies, and NestJS internal tool gateway.

## 2. Core Capabilities

1. **Workspace & Schedule Assistance:** Query classrooms, enrolled students, lesson schedules, and availability slots; propose classroom/lesson creation, rescheduling, completion, or cancellation.
2. **Board & Assignment Operations:** Create and publish board-backed assignments (`LearningBoard` + `BoardQuestion(mode="assignment")`), inspect submissions, and assist with assessment question authoring.
3. **Reporting & Analytical Insights:** Draft lesson reports (`parentCanView=false` until teacher review and explicit approval/submission) and synthesize student/classroom performance insights using backend-calculated statistics (never LLM-invented numbers).
4. **Classroom & Student Messaging:** Read classroom/student conversation summaries and propose classroom announcements or student messages (strictly prohibiting teacher-to-parent direct messaging).
5. **Platform & Policy Guidance:** Answer verified how-to questions and organization policy questions via Elasticsearch hybrid RAG.

## 3. Non-Goals

- Acting as an unrestricted general-purpose chatbot outside Eduvia's educational and organizational domain.
- Direct MySQL/Prisma database connections or bypassing NestJS business rules and RBAC guards.
- Direct client-to-Python public exposure (web and mobile clients always connect through `eduvia-backend`).
