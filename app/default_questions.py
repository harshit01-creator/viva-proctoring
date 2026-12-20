"""Built-in 'General viva (default)' question set seeded automatically without sample students."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any

from sqlalchemy.orm import Session as OrmSession

from app.models import Question, QuestionSet

DEFAULT_VIVA_SET_ID = "general-viva-default"
DEFAULT_VIVA_SET_LABEL = "General viva (default)"

DEFAULT_VIVA_QUESTIONS: list[dict[str, Any]] = [
    {
        "q_id": "GV-01",
        "question": "Explain your project and the main problem it solves.",
        "max_marks": 5.0,
        "model_answer": (
            "Our project builds an offline system that solves a concrete real-world problem "
            "for target users with clear input-to-output workflow."
        ),
        "concepts": [
            {
                "id": "c1",
                "text": "states the core problem and target users clearly",
                "keywords": ["problem", "solve", "users", "purpose", "need", "gap"],
                "alt_phrases": [
                    "explains who benefits and what issue it fixes",
                    "describes the real-world challenge the project addresses",
                    "identifies the gap we built this to handle",
                ],
                "followup": "Who are the primary users and what specific pain point do they face today?",
                "marks": 2.0,
            },
            {
                "id": "c2",
                "text": "summarizes what the solution does end to end",
                "keywords": ["input", "output", "workflow", "system", "pipeline", "feature"],
                "alt_phrases": [
                    "walks through how data moves from start to result",
                    "gives a clear overview of the main functionality",
                    "explains how a user interacts with the system step by step",
                ],
                "followup": "Walk me through one complete user flow from start to finish.",
                "marks": 2.0,
            },
            {
                "id": "c3",
                "text": "explains practical impact or measurable benefit",
                "keywords": ["benefit", "impact", "improve", "faster", "reduce", "offline"],
                "alt_phrases": [
                    "shows why this approach is better than manual work",
                    "highlights time, cost, or accuracy savings",
                    "states the practical value delivered by the system",
                ],
                "followup": "How do you measure whether your solution improves over existing alternatives?",
                "marks": 1.0,
            },
        ],
    },
    {
        "q_id": "GV-02",
        "question": "Which technologies, frameworks, or models did you choose and why?",
        "max_marks": 5.0,
        "model_answer": (
            "We chose each language, framework, database, and model based on project constraints, "
            "trade-offs against alternatives, and fit for the hardware budget."
        ),
        "concepts": [
            {
                "id": "c1",
                "text": "names concrete technologies used in the stack",
                "keywords": ["python", "fastapi", "sqlite", "docker", "react", "model", "framework", "database"],
                "alt_phrases": [
                    "lists the actual programming tools and libraries chosen",
                    "identifies the backend, storage, or UI components in use",
                    "specifies the models or frameworks powering the project",
                ],
                "followup": "Which component handles your core data processing and storage?",
                "marks": 2.0,
            },
            {
                "id": "c2",
                "text": "justifies choices against constraints and trade-offs",
                "keywords": ["because", "tradeoff", "constraint", "memory", "speed", "alternative", "lightweight"],
                "alt_phrases": [
                    "explains why this option beat other candidates",
                    "connects the tech pick to CPU, RAM, latency, or offline limits",
                    "compares chosen tools with rejected alternatives",
                ],
                "followup": "What alternative did you consider and why did you reject it?",
                "marks": 2.0,
            },
            {
                "id": "c3",
                "text": "explains how the components integrate together",
                "keywords": ["api", "connect", "integrate", "communicate", "endpoint", "interface"],
                "alt_phrases": [
                    "shows how frontend, backend, and storage talk to each other",
                    "describes the contract linking modules cleanly",
                    "explains how different layers work as one application",
                ],
                "followup": "How do modules exchange data across your system boundaries?",
                "marks": 1.0,
            },
        ],
    },
    {
        "q_id": "GV-03",
        "question": "Describe a difficult bug or problem you faced and how you solved it.",
        "max_marks": 5.0,
        "model_answer": (
            "We reproduced a specific failure, diagnosed its root cause from logs or data, "
            "applied a targeted fix, and verified the issue no longer occurred."
        ),
        "concepts": [
            {
                "id": "c1",
                "text": "describes the specific symptom or failure observed",
                "keywords": ["bug", "error", "crash", "slow", "fail", "missed", "timeout"],
                "alt_phrases": [
                    "identifies what broke or behaved unexpectedly",
                    "explains the exact issue seen during development",
                    "points to the concrete failure scenario encountered",
                ],
                "followup": "How did you first notice that something was going wrong?",
                "marks": 1.5,
            },
            {
                "id": "c2",
                "text": "explains root-cause diagnosis using evidence",
                "keywords": ["cause", "diagnose", "log", "debug", "trace", "inspect", "profile"],
                "alt_phrases": [
                    "shows how they tracked down why the bug happened",
                    "mentions checking logs, measurements, or stepping through code",
                    "pinpoints the underlying technical cause instead of guessing",
                ],
                "followup": "What diagnostic data confirmed the root cause?",
                "marks": 2.0,
            },
            {
                "id": "c3",
                "text": "states the fix and how resolution was confirmed",
                "keywords": ["fix", "resolved", "verify", "retest", "patch", "solved"],
                "alt_phrases": [
                    "explains the change made and confirms the bug went away",
                    "describes how they tested that the fix actually worked",
                    "verifies the solution stopped the failure from repeating",
                ],
                "followup": "How did you ensure the fix did not break existing behavior?",
                "marks": 1.5,
            },
        ],
    },
    {
        "q_id": "GV-04",
        "question": "How did you test and validate your system?",
        "max_marks": 5.0,
        "model_answer": (
            "We combined automated unit and integration tests with real edge-case testing "
            "and measured key quality or performance metrics."
        ),
        "concepts": [
            {
                "id": "c1",
                "text": "describes automated or structured test coverage",
                "keywords": ["unit", "integration", "pytest", "automated", "test", "end-to-end"],
                "alt_phrases": [
                    "covers individual functions as well as full API flows",
                    "runs repeatable test suites before shipping changes",
                    "mentions writing test scripts for core features",
                ],
                "followup": "What kinds of edge cases do your tests explicitly verify?",
                "marks": 2.0,
            },
            {
                "id": "c2",
                "text": "includes failure, error, or boundary case verification",
                "keywords": ["edge", "invalid", "fail", "reject", "boundary", "error", "negative"],
                "alt_phrases": [
                    "checks bad inputs, timeouts, or missing resources",
                    "verifies invalid requests are blocked cleanly",
                    "tests extreme or unexpected scenarios",
                ],
                "followup": "How does your system behave when an unexpected or malformed input arrives?",
                "marks": 1.5,
            },
            {
                "id": "c3",
                "text": "reports concrete observed metrics or validation results",
                "keywords": ["latency", "accuracy", "memory", "measured", "result", "pass"],
                "alt_phrases": [
                    "cites real numbers measured during testing",
                    "mentions response time, resource usage, or pass counts",
                    "backs claims with observed test outputs",
                ],
                "followup": "What measured result gave you confidence in your build?",
                "marks": 1.5,
            },
        ],
    },
    {
        "q_id": "GV-05",
        "question": "What are the main limitations or failure modes of your current system?",
        "max_marks": 5.0,
        "model_answer": (
            "Every system has boundaries: ours has hardware, accuracy, or environment limits "
            "that are documented along with why they happen."
        ),
        "concepts": [
            {
                "id": "c1",
                "text": "honestly identifies at least two real technical limitations",
                "keywords": ["limitation", "limit", "cannot", "weak", "miss", "false", "single"],
                "alt_phrases": [
                    "admits where the current system falls short",
                    "lists real scenarios where detection or scaling degrades",
                    "points out explicit constraints without overclaiming",
                ],
                "followup": "Which limitation is most critical under real deployment conditions?",
                "marks": 2.0,
            },
            {
                "id": "c2",
                "text": "explains the reason behind the limitation",
                "keywords": ["because", "hardware", "cpu", "dataset", "lighting", "noise", "scope"],
                "alt_phrases": [
                    "connects the weakness to model weights, compute, or scope",
                    "explains technically why that failure happens",
                    "describes the trade-off causing the constraint",
                ],
                "followup": "Why does that failure mode happen with your current design?",
                "marks": 1.5,
            },
            {
                "id": "c3",
                "text": "mentions current mitigations or safeguards around the gap",
                "keywords": ["fallback", "guard", "warn", "document", "mitigate", "handle"],
                "alt_phrases": [
                    "shows how the app fails safely or informs the user",
                    "explains backup rules used when a model is uncertain",
                    "describes safeguards that reduce risk despite the limit",
                ],
                "followup": "How do you prevent that limitation from causing silent failures?",
                "marks": 1.5,
            },
        ],
    },
    {
        "q_id": "GV-06",
        "question": "What would you improve or extend next if given more time?",
        "max_marks": 5.0,
        "model_answer": (
            "Prioritized next steps target the biggest current bottlenecks, backed by a practical "
            "architecture or dataset plan."
        ),
        "concepts": [
            {
                "id": "c1",
                "text": "proposes specific, realistic future enhancements",
                "keywords": ["improve", "extend", "add", "upgrade", "scale", "fine-tune", "liveness"],
                "alt_phrases": [
                    "names concrete features or quality upgrades to build next",
                    "gives actionable improvements rather than vague wishes",
                    "targets missing capabilities cleanly",
                ],
                "followup": "Which single improvement would deliver the biggest user impact first?",
                "marks": 2.0,
            },
            {
                "id": "c2",
                "text": "connects improvements directly to current bottlenecks",
                "keywords": ["bottleneck", "accuracy", "latency", "security", "scale", "weakness"],
                "alt_phrases": [
                    "ties each planned change back to a measured weakness",
                    "explains why this upgrade matters for reliability or scale",
                    "prioritizes fixes for known gaps",
                ],
                "followup": "What current metric or pain point would that upgrade improve?",
                "marks": 1.5,
            },
            {
                "id": "c3",
                "text": "outlines a practical implementation path",
                "keywords": ["database", "dataset", "queue", "service", "deploy", "architecture"],
                "alt_phrases": [
                    "explains briefly how the extension would be built",
                    "shows awareness of deployment or data requirements",
                    "describes realistic engineering steps",
                ],
                "followup": "What data or infrastructure would you need to implement it?",
                "marks": 1.5,
            },
        ],
    },
    {
        "q_id": "GV-07",
        "question": "How did you organize tasks, version control, and teamwork during the project?",
        "max_marks": 5.0,
        "model_answer": (
            "We divided responsibilities clearly, tracked code incrementally in git, "
            "and verified modules continuously as features came together."
        ),
        "concepts": [
            {
                "id": "c1",
                "text": "explains individual ownership and clear role division",
                "keywords": ["module", "own", "built", "divide", "role", "responsibility"],
                "alt_phrases": [
                    "states clearly who worked on which parts of the project",
                    "describes how work was split cleanly across contributors",
                    "explains their personal contribution honestly",
                ],
                "followup": "Which module did you personally implement from scratch?",
                "marks": 2.0,
            },
            {
                "id": "c2",
                "text": "describes version control, incremental builds, or review workflow",
                "keywords": ["git", "commit", "branch", "tag", "review", "incremental"],
                "alt_phrases": [
                    "uses small commits and verification before merging changes",
                    "tracks releases and fixes cleanly in source control",
                    "builds one module at a time instead of everything at once",
                ],
                "followup": "How did you avoid breaking working modules as you added new ones?",
                "marks": 1.5,
            },
            {
                "id": "c3",
                "text": "mentions resolving blockers or syncing across team members",
                "keywords": ["sync", "communicate", "blocker", "coordinate", "demo", "feedback"],
                "alt_phrases": [
                    "explains how integration issues or schedule slips were handled",
                    "describes regular check-ins and shared debugging",
                    "shows collaboration around interfaces and testing",
                ],
                "followup": "How did you coordinate when two components needed to connect?",
                "marks": 1.5,
            },
        ],
    },
    {
        "q_id": "GV-08",
        "question": "What was the most important technical lesson you learned building this project?",
        "max_marks": 5.0,
        "model_answer": (
            "Key engineering lessons came from measuring assumptions against real behavior, "
            "designing graceful fallbacks, and prioritizing reliability."
        ),
        "concepts": [
            {
                "id": "c1",
                "text": "identifies a concrete engineering insight or surprise",
                "keywords": ["learned", "realized", "assumption", "surprised", "important", "lesson"],
                "alt_phrases": [
                    "shares something they discovered only by building and measuring",
                    "reflects on how real inputs differed from expectations",
                    "states a clear technical takeaway from the project",
                ],
                "followup": "What did real-world testing show that you did not expect initially?",
                "marks": 2.0,
            },
            {
                "id": "c2",
                "text": "links the lesson to concrete evidence from the project",
                "keywords": ["benchmark", "test", "memory", "model", "timeout", "fallback", "docker"],
                "alt_phrases": [
                    "backs the takeaway with an actual incident, metric, or redesign",
                    "gives a real example from building or debugging this app",
                    "connects the insight to specific code or system behavior",
                ],
                "followup": "How did that discovery change the design of your system?",
                "marks": 2.0,
            },
            {
                "id": "c3",
                "text": "explains how it guides future engineering decisions",
                "keywords": ["next", "future", "design", "always", "verify", "measure"],
                "alt_phrases": [
                    "describes what they would do differently on day one next time",
                    "turns the experience into a reusable engineering habit",
                    "shows growth as a developer from the project",
                ],
                "followup": "What would you set up first if starting a similar project tomorrow?",
                "marks": 1.0,
            },
        ],
    },
]


def ensure_default_question_set(db: OrmSession) -> QuestionSet:
    """Create the built-in 'General viva (default)' set with 8 questions if absent."""
    qset = db.get(QuestionSet, DEFAULT_VIVA_SET_ID)
    if qset is None:
        qset = QuestionSet(
            id=DEFAULT_VIVA_SET_ID,
            label=DEFAULT_VIVA_SET_LABEL,
            version=1,
            shuffle=False,
            created_at=datetime.now(timezone.utc),
        )
        db.add(qset)
        db.flush()
    existing_count = (
        db.query(Question.id)
        .filter(Question.question_set_id == DEFAULT_VIVA_SET_ID)
        .count()
    )
    if existing_count == 0:
        for idx, item in enumerate(DEFAULT_VIVA_QUESTIONS):
            db.add(
                Question(
                    q_id=str(item["q_id"]),
                    question_set_id=DEFAULT_VIVA_SET_ID,
                    order_index=idx,
                    question=str(item["question"]),
                    max_marks=float(item["max_marks"]),
                    model_answer=item.get("model_answer"),
                    concepts_json=json.dumps(item["concepts"]),
                )
            )
    db.commit()
    db.refresh(qset)
    return qset
