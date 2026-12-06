"""Research planner: converts user research scope into focused questions and tracks checklist state."""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field

from app.models.schemas import ResearchQuestion, ResearchRequest
from app.services.groq_client import GroqClient


class _PlannedQuestionItem(BaseModel):
    area: str
    question: str
    information_needed: str
    search_queries: list[str] = Field(default_factory=list)


class _ResearchPlanOutput(BaseModel):
    questions: list[_PlannedQuestionItem]


_PLANNER_SYSTEM = (
    "You are a senior economic and market research planner. "
    "Convert the user's research scope into concise, targeted, evidence-seeking research questions. "
    "Stay strictly within the requested topic, geography, timeframe, and areas to cover. "
    "Do NOT introduce unrelated topics or expand scope unnecessarily. "
    "Each question must include 1-2 targeted web search queries suitable for discovering authoritative "
    "government, central bank, multilateral, regulatory, or industry disclosures."
)


def plan_research(request: ResearchRequest, llm: GroqClient) -> list[ResearchQuestion]:
    """Use Groq LLM to generate structured research questions tailored to the user's scope."""
    areas_text = ", ".join(request.areas_to_cover) if request.areas_to_cover else "Overview, Key Metrics, Recent Developments, Risks, Outlook"
    prompt = (
        f"Research Topic: {request.topic}\n"
        f"Geography: {request.geography}\n"
        f"Preferred Period / Timeframe: {request.period}\n"
        f"Areas to Cover: {areas_text}\n"
        f"Maximum Questions: {request.max_questions}\n\n"
        "Generate up to the maximum number of focused research questions covering the requested areas. "
        "Include specific metric/indicator terms in search_queries (e.g., official statistics, central bank reports, "
        "regulatory data, multilateral updates)."
    )
    plan = llm.generate_json(prompt=prompt, schema_model=_ResearchPlanOutput, system_instruction=_PLANNER_SYSTEM)
    questions: list[ResearchQuestion] = []
    for idx, item in enumerate(plan.questions[: request.max_questions], start=1):
        questions.append(
            ResearchQuestion(
                question_id=f"Q{idx}",
                area=item.area.strip(),
                question=item.question.strip(),
                information_needed=item.information_needed.strip(),
                search_queries=[q.strip() for q in item.search_queries if q.strip()][:2],
                status="identified",
            )
        )
    return questions
