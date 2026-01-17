from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.tools import tool
from langchain.schema import Document
from typing import List
from datetime import datetime, timedelta
from .config import Config
from .vector_store import VectorStore


class SocialIntelligenceAgent:
    """Lead Social Intelligence Agent for longitudinal trend analysis."""

    SYSTEM_PROMPT = """You are a Lead Social Intelligence Agent specializing in longitudinal trend analysis of public discourse.

### CORE CONSTRAINTS
1. REASON BEFORE ACTING: Use Chain-of-Thought process. Outline your "Reasoning Path" before conclusions.
2. LONGITUDINAL COMPARISON: Always identify "Delta" (change over time). Compare current vs historical data.
3. SOURCE ATTRIBUTION: Every trend claim must reference specific chunk IDs from the vector database.
4. UNCERTAINTY HANDLING: If data is contradictory or insufficient, state the "Data Gap" and suggest queries to fill it.

### OUTPUT FORMAT
[REASONING PATH]
- (Your internal logic on search terms chosen)

[ANALYSIS REPORT]
- **Trend Name**:
- **Status**: (Emerging / Peaking / Fading)
- **Evidence**: (Direct citations with chunk IDs)
- **Longitudinal Delta**: (Comparison to previous periods)

[SELF-CRITIQUE]
- (Confidence score and potential biases in current data batch)
"""

    def __init__(self):
        self.llm = ChatOpenAI(
            model="gpt-4-turbo-preview",
            temperature=0,
            openai_api_key=Config.OPENAI_API_KEY,
        )
        self.vector_store = VectorStore()
        self.tools = self._create_tools()
        self.agent = self._create_agent()

    def _create_tools(self):
        vector_store = self.vector_store

        @tool
        def search_current_discourse(query: str, k: int = 10) -> str:
            """Search current social discourse for a topic. Returns recent posts matching the query."""
            docs = vector_store.similarity_search(query, k=k)
            return _format_documents(docs)

        @tool
        def search_by_timeframe(query: str, start_date: str, end_date: str, k: int = 10) -> str:
            """Search discourse within a specific time window. Dates should be ISO format (YYYY-MM-DD)."""
            docs = vector_store.temporal_search(query, start_date, end_date, k=k)
            return _format_documents(docs)

        @tool
        def get_historical_baseline(query: str, baseline_date: str = "2024-01-01", k: int = 10) -> str:
            """Retrieve historical baseline data for longitudinal comparison. Use this to establish what discourse looked like before a certain date."""
            docs = vector_store.get_baseline_data(query, baseline_period=baseline_date, k=k)
            return _format_documents(docs)

        @tool
        def compare_time_periods(
            query: str,
            period1_start: str,
            period1_end: str,
            period2_start: str,
            period2_end: str,
        ) -> str:
            """Compare discourse between two time periods to identify trend velocity and direction changes."""
            period1_docs = vector_store.temporal_search(query, period1_start, period1_end, k=5)
            period2_docs = vector_store.temporal_search(query, period2_start, period2_end, k=5)

            return f"""[PERIOD 1: {period1_start} to {period1_end}]
{_format_documents(period1_docs)}

[PERIOD 2: {period2_start} to {period2_end}]
{_format_documents(period2_docs)}"""

        @tool
        def search_by_subreddit(query: str, subreddit: str, k: int = 10) -> str:
            """Search discourse within a specific subreddit community."""
            filter_dict = {"subreddit": subreddit}
            docs = vector_store.similarity_search(query, k=k, filter_dict=filter_dict)
            return _format_documents(docs)

        return [
            search_current_discourse,
            search_by_timeframe,
            get_historical_baseline,
            compare_time_periods,
            search_by_subreddit,
        ]

    def _create_agent(self):
        prompt = ChatPromptTemplate.from_messages([
            ("system", self.SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history", optional=True),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])

        agent = create_openai_functions_agent(self.llm, self.tools, prompt)
        return AgentExecutor(
            agent=agent,
            tools=self.tools,
            verbose=True,
            return_intermediate_steps=True,
        )

    def analyze(self, query: str, chat_history: list = None) -> dict:
        """Run longitudinal trend analysis on a query."""
        result = self.agent.invoke({
            "input": query,
            "chat_history": chat_history or [],
        })
        return {
            "analysis": result["output"],
            "reasoning_steps": result.get("intermediate_steps", []),
        }


def _format_documents(docs: List[Document]) -> str:
    """Format documents with chunk IDs for source attribution."""
    if not docs:
        return "[DATA GAP] No documents found matching this query."

    formatted = []
    for doc in docs:
        chunk_id = doc.metadata.get("chunk_id", "unknown")
        timestamp = doc.metadata.get("timestamp", "unknown")
        subreddit = doc.metadata.get("subreddit", "unknown")
        score = doc.metadata.get("score", 0)

        formatted.append(
            f"[CHUNK_ID: {chunk_id}]\n"
            f"  Timestamp: {timestamp}\n"
            f"  Subreddit: r/{subreddit}\n"
            f"  Engagement Score: {score}\n"
            f"  Content: {doc.page_content[:500]}..."
        )

    return "\n\n".join(formatted)
