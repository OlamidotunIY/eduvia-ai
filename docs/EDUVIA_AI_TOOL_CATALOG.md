# Eduvia AI — Authorized Tool Catalog

All tools below map exclusively to existing CQRS queries/commands in `eduvia-backend` and execute through `/internal/ai/tools/execute` or `/internal/ai/actions/propose`. No arbitrary SQL or HTTP tools exist.

## 1. Classroom & Student Operations

| Tool Name | Mode | Default Policy | Backing NestJS Handler |
|---|---|---|---|
| `get_my_classrooms` | Read | Auto | `ListClassroomsHandler` |
| `get_classroom_details` | Read | Auto | `GetClassroomByIdHandler` |
| `get_classroom_students` | Read | Auto | `GetClassroomStudentsHandler` |
| `search_organization_students` | Read | Auto | `SearchOrganizationStudentsQuery` *(Phase 4)* |
| `get_student_academic_profile` | Read | Auto | `GetStudentAcademicProfileQuery` *(Phase 4)* |
| `create_classroom` | Write | Approval | `CreateClassroomHandler` |
| `update_classroom` | Write | Approval | `UpdateClassroomHandler` |
| `pause_classroom` / `close_classroom` | Write | Explicit Approval | `PauseClassroomHandler` / `CloseClassroomHandler` |
| `enroll_student` / `remove_student` | Write | Approval | `EnrollStudentHandler` / `RemoveStudentHandler` |

## 2. Lesson Scheduling

| Tool Name | Mode | Default Policy | Backing NestJS Handler |
|---|---|---|---|
| `get_my_lessons` | Read | Auto | `ListLessonsHandler` |
| `get_lesson_details` | Read | Auto | `GetLessonByIdHandler` |
| `schedule_lesson` / `reschedule_lesson` | Write | Approval | `ScheduleLessonHandler` / `RescheduleLessonHandler` |
| `start_lesson` / `complete_lesson` / `cancel_lesson` | Write | Approval | `StartLessonHandler` / `CompleteLessonHandler` / `CancelLessonHandler` |
| `assign_cover_teacher` | Write | Approval | `AssignCoverTeacherHandler` |

## 3. Learning Board & Assignment Operations (Board-First Model)

| Tool Name | Mode | Default Policy | Backing NestJS Handler |
|---|---|---|---|
| `get_assignment_details` | Read | Auto | `GetBoardByLessonIdHandler` / `ListBoardQuestionsHandler` |
| `get_assignment_submissions` | Read | Auto | `ListStudentResponsesHandler` |
| `create_assignment` / `update_assignment` | Write | Draft=Auto / Mutate=Approval | `AttachBoardQuestionHandler(mode="assignment")` + `SaveLessonPlanHandler` |
| `publish_assignment` | Write | Approval | `SwitchBoardModeHandler` + `BoardQuestion` publish |
| `generate_assessment_questions` | Draft | Auto (draft) | `GenerateQuestionsHandler` (`isPublished: false`) |

## 4. Progress, Mastery & Reporting

| Tool Name | Mode | Default Policy | Backing NestJS Handler |
|---|---|---|---|
| `get_student_progress` / `get_student_mastery` | Read | Auto | `GetStudentProgressHandler` / `GetStudentMasteryHandler` |
| `get_classroom_performance_summary` | Read | Auto | `GetClassroomPerformanceSummaryQuery` *(Phase 8)* |
| `get_organization_analytics` | Read | Auto (`analytics:read`) | `GetOrgAnalyticsHandler` |
| `generate_lesson_report_draft` | Draft | Auto (draft only) | `CreateLessonReportHandler` + `AttachAiSummaryHandler` |
| `submit_lesson_report` | Write | Explicit Approval | `ApproveAiSummaryHandler` + `SubmitLessonReportHandler` |

## 5. Messaging (`MessagingModule`)

| Tool Name | Mode | Default Policy | Backing NestJS Handler |
|---|---|---|---|
| `get_classroom_messages` | Read | Auto | `GetUserConversationsHandler` / `GetConversationDetailHandler` |
| `send_classroom_message` | Write | Approval | `SendMessageHandler` (`classroom_group`) |
| `send_student_message` | Write | Approval | `CreateConversationHandler` + `SendMessageHandler` *(strictly rejects parent messaging by teachers)* |
