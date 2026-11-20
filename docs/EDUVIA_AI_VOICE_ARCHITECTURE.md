# Eduvia AI — Voice Architecture

## 1. Unified Agent Principle

Voice and text inputs share the **same** Central Teacher AI Agent, conversation history (`AIMessage(input_mode="voice")`), RBAC checks, delegation policies, and human-in-the-loop approval requirements. Voice never unlocks silent write execution.

## 2. Phase 9a — Turn-Based Voice (`POST /v1/voice/turn`)

1. Client uploads audio clip via NestJS BFF (`POST /organizations/:orgId/ai/conversations/:id/voice`).
2. NestJS verifies auth/org/billing, mints `X-Eduvia-Teacher-Context`, and forwards audio to `eduvia-ai`.
3. `eduvia-ai` runs **Speech-to-Text (STT)** -> executes the **standard Agent Turn** -> runs **Text-to-Speech (TTS)** on the spoken summary -> returns transcript, structured citations/proposals, and synthesized audio stream.
4. For state-changing proposals triggered by voice, the UI displays the structured approval card (or awaits an explicit spoken/tapped confirmation token bound to `proposalId` + `argumentsHash`).

## 3. Phase 9b — Real-Time Streaming Voice

- WebSocket/WebRTC audio gateway with Voice Activity Detection (VAD), streaming partial STT, token-level TTS synthesis, and user barge-in interruption handling.
- Tool status events stream live alongside audio frames while maintaining the identical `/internal/ai/*` security and audit guarantees.
