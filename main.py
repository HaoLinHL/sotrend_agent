#!/usr/bin/env python3
"""Social Trend Intelligence Agent - CLI Interface"""

import argparse
from src.config import Config
from src.apify_ingestion import ApifyIngestion
from src.vector_store import VectorStore
from src.agent import SocialIntelligenceAgent


def ingest_command(args):
    """Ingest social media data into Pinecone via Apify."""
    Config.validate()
    ingestion = ApifyIngestion()
    vector_store = VectorStore()

    platform = args.platform
    print(f"Fetching data from {platform}...")

    if platform == "reddit":
        subreddits = args.subreddits.split(",") if args.subreddits else None
        posts = list(ingestion.fetch_reddit(
            subreddits=subreddits,
            search_query=args.query,
            limit=args.limit,
            sort=args.sort,
        ))
    elif platform == "twitter":
        if not args.query:
            print("Error: --query is required for Twitter ingestion")
            return
        posts = list(ingestion.fetch_twitter(
            search_query=args.query,
            limit=args.limit,
        ))
    elif platform == "tiktok":
        if not args.query:
            print("Error: --query is required for TikTok ingestion")
            return
        posts = list(ingestion.fetch_tiktok(
            search_query=args.query,
            limit=args.limit,
        ))
    else:
        print(f"Unknown platform: {platform}")
        return

    print(f"Retrieved {len(posts)} posts. Ingesting into Pinecone...")
    count = vector_store.ingest_documents(posts)
    print(f"Successfully ingested {count} documents.")


def analyze_command(args):
    """Run trend analysis on a query."""
    Config.validate()
    agent = SocialIntelligenceAgent()

    print(f"\nAnalyzing: {args.query}\n")
    print("=" * 60)

    result = agent.analyze(args.query)
    print(result["analysis"])


def interactive_command(args):
    """Run interactive analysis session."""
    Config.validate()
    agent = SocialIntelligenceAgent()
    chat_history = []

    print("Social Intelligence Agent - Interactive Mode")
    print("Type 'quit' to exit, 'clear' to reset conversation history")
    print("=" * 60)

    while True:
        try:
            query = input("\nYour query: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if query.lower() == "quit":
            print("Goodbye!")
            break
        elif query.lower() == "clear":
            chat_history = []
            print("Conversation history cleared.")
            continue
        elif not query:
            continue

        result = agent.analyze(query, chat_history)
        print("\n" + result["analysis"])

        chat_history.extend([
            {"role": "user", "content": query},
            {"role": "assistant", "content": result["analysis"]},
        ])


def main():
    parser = argparse.ArgumentParser(
        description="Social Trend Intelligence Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Ingest Reddit data about NYC housing
  python main.py ingest reddit -s nyc,nycapartments -q "housing market" -l 200

  # Ingest Twitter data
  python main.py ingest twitter -q "NYC rent prices" -l 100

  # Analyze trends
  python main.py analyze "What are the emerging trends in NYC housing sentiment?"

  # Interactive mode
  python main.py interactive
        """,
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest social media data via Apify")
    ingest_parser.add_argument(
        "platform",
        choices=["reddit", "twitter", "tiktok"],
        help="Social media platform to scrape",
    )
    ingest_parser.add_argument(
        "-s", "--subreddits",
        help="Comma-separated subreddits (Reddit only, e.g., 'nyc,realestate')",
    )
    ingest_parser.add_argument("-q", "--query", help="Search query")
    ingest_parser.add_argument("-l", "--limit", type=int, default=100, help="Number of posts (default: 100)")
    ingest_parser.add_argument(
        "--sort",
        default="top",
        choices=["top", "hot", "new", "rising"],
        help="Sort order for Reddit (default: top)",
    )
    ingest_parser.set_defaults(func=ingest_command)

    # Analyze command
    analyze_parser = subparsers.add_parser("analyze", help="Analyze a trend query")
    analyze_parser.add_argument("query", help="The trend query to analyze")
    analyze_parser.set_defaults(func=analyze_command)

    # Interactive command
    interactive_parser = subparsers.add_parser("interactive", help="Interactive analysis session")
    interactive_parser.set_defaults(func=interactive_command)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    args.func(args)


if __name__ == "__main__":
    main()
