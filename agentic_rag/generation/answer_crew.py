"""The agents, their tasks and the guardrails that check their work. The prompts are in ``agentic_rag/prompts``.

No ``from __future__ import annotations`` here: CrewAI reads the return annotation of a guardrail at run time.
"""

from typing import Any

from crewai import Agent, BaseLLM, Crew, Process, Task, TaskOutput
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.lite_agent_output import LiteAgentOutput
from crewai.project import CrewBase, agent, task
from pydantic import PrivateAttr

from agentic_rag.core.settings import Settings
from agentic_rag.generation.answer_format import (
    Evidence,
    Fact,
    GroundedAnswer,
    Review,
    SearchPlan,
    contains_quote,
    parse_output,
)
from agentic_rag.generation.search_tool import DocumentSearchTool, SearchSession

__all__ = ["AnswerCrew"]


class _DiscardTaskOutputs:
    """CrewAI writes every task's output, which includes questions and document text, to a SQLite file and has no
    setting to turn that off."""

    def update(self, task_index: int, log: dict[str, Any]) -> None: ...

    def add(self, *args: Any, **kwargs: Any) -> None: ...

    def reset(self) -> None: ...

    def load(self) -> list[dict[str, Any]]:
        return []


class _StatelessCrew(Crew):
    _task_output_handler: Any = PrivateAttr(default_factory=_DiscardTaskOutputs)


@CrewBase
class AnswerCrew:
    """Build one for each question. ``AnswerFlow`` decides which of its three crews runs next."""

    agents: list[BaseAgent]
    tasks: list[Task]
    agents_config: Any = "../prompts/agents.yaml"
    tasks_config: Any = "../prompts/tasks.yaml"

    def __init__(self, llm: BaseLLM, session: SearchSession, settings: Settings) -> None:
        self._session = session
        self._quotes_sent_back = False
        self._options: dict[str, Any] = {
            "llm": llm,
            "max_iter": settings.crewai_max_iter,
            "max_execution_time": settings.crewai_max_seconds,
            "max_retry_limit": 0,  # the LLM client already retries once
            "allow_delegation": False,
            "respect_context_window": True,
        }

    @agent
    def planner(self) -> Agent:
        return Agent(config=self.agents_config["planner"], **self._options)

    @agent
    def researcher(self) -> Agent:
        tools = [DocumentSearchTool(self._session)]
        return Agent(config=self.agents_config["researcher"], tools=tools, **self._options)

    @agent
    def writer(self) -> Agent:
        return Agent(config=self.agents_config["writer"], **self._options)

    @agent
    def reviewer(self) -> Agent:
        return Agent(config=self.agents_config["reviewer"], **self._options)

    @task
    def plan_searches(self) -> Task:
        return Task(config=self.tasks_config["plan_searches"], output_pydantic=SearchPlan)

    @task
    def gather_evidence(self) -> Task:
        return Task(
            config=self.tasks_config["gather_evidence"],
            output_pydantic=Evidence,
            guardrail=self.check_quotes,
            guardrail_max_retries=2,
        )

    @task
    def write_answer(self) -> Task:
        return Task(
            config=self.tasks_config["write_answer"],
            output_pydantic=GroundedAnswer,
            guardrail=self.check_citations,
            guardrail_max_retries=1,
        )

    @task
    def review_answer(self) -> Task:
        return Task(config=self.tasks_config["review_answer"], output_pydantic=Review)

    def planning(self) -> Crew:
        return self._crew(self.plan_searches())

    def research(self) -> Crew:
        return self._crew(self.gather_evidence())

    def writing(self) -> Crew:
        return self._crew(self.write_answer(), self.review_answer())

    def is_proven(self, fact: Fact) -> bool:
        source = self._session.seen.get(fact.chunk_id)
        return source is not None and contains_quote(source.chunk.text, fact.quote)

    def check_quotes(self, output: TaskOutput | LiteAgentOutput) -> tuple[bool, Any]:
        """Guardrail: facts whose quote is not in the cited chunk go back to the researcher once. ``AnswerFlow`` drops
        whatever is still unproven after that."""
        evidence = parse_output(output, Evidence)
        if evidence is None:
            return False, "Return the facts in the requested structure."
        output.pydantic = evidence
        wrong = [fact for fact in evidence.facts if not self.is_proven(fact)]
        if wrong and not self._quotes_sent_back:
            self._quotes_sent_back = True
            listed = "\n".join(f'- chunk {fact.chunk_id}: "{fact.quote}"' for fact in wrong)
            return False, (
                "These quotes are not in the chunk they are credited to. Copy the exact words and the right chunk id, "
                f"or drop the fact. Keep the facts that are correct.\n{listed}"
            )
        return True, output

    def check_citations(self, output: TaskOutput | LiteAgentOutput) -> tuple[bool, Any]:
        """Guardrail: only chunks that were retrieved for this question may be cited."""
        answer = parse_output(output, GroundedAnswer)
        if answer is None or not answer.answer.strip():
            return False, "Return an answer and its citations in the requested structure."
        output.pydantic = answer
        unknown = [chunk_id for chunk_id in answer.citations if chunk_id not in self._session.seen]
        if unknown:
            return False, f"These chunk ids are not in the verified facts: {', '.join(unknown)}. Copy ids exactly."
        return True, output

    @staticmethod
    def _crew(*tasks: Task) -> Crew:
        agents = [task.agent for task in tasks if task.agent is not None]
        return _StatelessCrew(
            agents=agents, tasks=list(tasks), process=Process.sequential, cache=False, memory=False, tracing=False
        )
 