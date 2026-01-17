# Social Trend Intelligence Agent

A LangChain-powered agent for longitudinal trend analysis of public discourse across social media platforms. Built for researchers, analysts, and organizations that need to track how conversations evolve over time.

## Why This Agent?

Traditional social listening tools provide snapshots—what people are saying *right now*. This agent is designed for **longitudinal analysis**: understanding how discourse *changes* over time.

### Key Capabilities

- **Temporal Comparison**: Compare discourse between time periods to identify trend velocity (emerging, peaking, fading)
- **Source Attribution**: Every insight is backed by specific document references from the vector database
- **Multi-Platform Ingestion**: Collect data from Reddit, Twitter/X, and TikTok via Apify
- **Semantic Search**: Find conceptually related content, not just keyword matches
- **Chain-of-Thought Reasoning**: The agent explains its reasoning path, making analysis transparent and auditable

### Use Cases

- **Market Research**: Track shifting consumer sentiment toward products, brands, or industries
- **Policy Analysis**: Monitor public reaction to policy changes over time
- **Academic Research**: Study the evolution of public discourse on social issues
- **Crisis Monitoring**: Detect emerging narratives and track their spread

## Architecture

```
┌─────────────────┐     ┌──────────────┐     ┌─────────────────┐
│  Social Media   │────▶│    Apify     │────▶│    Pinecone     │
│ (Reddit/X/TikTok)│     │  Scrapers    │     │  Vector Store   │
└─────────────────┘     └──────────────┘     └────────┬────────┘
                                                      │
                                                      ▼
┌─────────────────┐     ┌──────────────┐     ┌─────────────────┐
│     User        │◀───▶│  LangChain   │◀───▶│    OpenAI       │
│     Query       │     │    Agent     │     │   Embeddings    │
└─────────────────┘     └──────────────┘     └─────────────────┘
```

### Data Flow

1. **Ingestion**: Social media posts are scraped via Apify actors, normalized to a common schema, and embedded into Pinecone with temporal metadata
2. **Query**: User queries trigger the LangChain agent, which has access to temporal search tools
3. **Analysis**: The agent retrieves relevant documents across time periods, compares them, and synthesizes insights with source attribution

## Tech Stack

| Component | Technology |
|-----------|------------|
| Agent Framework | LangChain |
| LLM | OpenAI GPT-4 Turbo |
| Vector Database | Pinecone (Serverless) |
| Embeddings | OpenAI text-embedding-ada-002 |
| Data Ingestion | Apify (Reddit, Twitter, TikTok actors) |

## Installation

```bash
git clone https://github.com/HaoLinHL/sotrend_agent.git
cd sotrend_agent
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your API keys
```

### Required API Keys

| Service | Purpose | Get Key |
|---------|---------|---------|
| OpenAI | LLM + Embeddings | https://platform.openai.com/api-keys |
| Pinecone | Vector Storage | https://app.pinecone.io |
| Apify | Social Media Scraping | https://console.apify.com/account/integrations |

## Usage

### 1. Ingest Data

```bash
# Reddit - multiple subreddits with search query
python main.py ingest reddit -s nyc,nycapartments,AskNYC -q "housing rent" -l 200

# Twitter - search query
python main.py ingest twitter -q "NYC housing market" -l 100

# TikTok - search query
python main.py ingest tiktok -q "apartment hunting NYC" -l 50
```

### 2. Analyze Trends

```bash
# Single query analysis
python main.py analyze "What are the emerging trends in NYC housing sentiment?"

# Interactive session (maintains conversation context)
python main.py interactive
```

### CLI Reference

```
usage: main.py [-h] {ingest,analyze,interactive} ...

Social Trend Intelligence Agent

positional arguments:
  {ingest,analyze,interactive}
    ingest              Ingest social media data via Apify
    analyze             Analyze a trend query
    interactive         Interactive analysis session

Ingest options:
  platform              reddit | twitter | tiktok
  -s, --subreddits      Comma-separated subreddits (Reddit only)
  -q, --query           Search query
  -l, --limit           Number of posts (default: 100)
  --sort                Sort order: top | hot | new | rising (Reddit only)
```

## Agent Tools

The agent has access to specialized tools for longitudinal analysis:

| Tool | Description |
|------|-------------|
| `search_current_discourse` | Semantic search across all ingested content |
| `search_by_timeframe` | Search within a specific date range |
| `get_historical_baseline` | Retrieve historical data for delta comparison |
| `compare_time_periods` | Compare two time periods to identify trend direction |
| `search_by_subreddit` | Filter search to specific communities |

## Output Format

The agent follows a structured output format:

```
[REASONING PATH]
- Internal logic on search term selection

[ANALYSIS REPORT]
- Trend Name: <identified trend>
- Status: Emerging | Peaking | Fading
- Evidence: <citations with chunk IDs>
- Longitudinal Delta: <comparison to previous periods>

[SELF-CRITIQUE]
- Confidence score and potential data biases
```

## Project Structure

```
sotrend_agent/
├── main.py                  # CLI entrypoint
├── requirements.txt         # Python dependencies
├── .env.example             # Environment template
├── src/
│   ├── __init__.py
│   ├── config.py            # Configuration management
│   ├── apify_ingestion.py   # Multi-platform data ingestion
│   ├── vector_store.py      # Pinecone integration
│   └── agent.py             # LangChain agent definition
└── tests/
```

## Extending the Agent

### Adding New Platforms

1. Add the Apify actor ID to `ACTORS` dict in `src/apify_ingestion.py`
2. Create a `fetch_<platform>` method
3. Create a `_normalize_<platform>_post` method to convert to common schema
4. Update `main.py` CLI to support the new platform

### Adding New Tools

Add tools in the `_create_tools` method of `SocialIntelligenceAgent`:

```python
@tool
def my_custom_tool(query: str) -> str:
    """Description of what this tool does."""
    # Implementation
    return result

self.tools.append(my_custom_tool)
```

## Limitations

- **Data Recency**: Analysis quality depends on ingested data—run regular ingestion jobs for current trends
- **Rate Limits**: Apify actors have usage limits on free tier (~$5/month credit)
- **Platform Coverage**: Currently supports Reddit, Twitter, TikTok; other platforms require additional Apify actors

## License

MIT
