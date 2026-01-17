from apify_client import ApifyClient
from datetime import datetime
from typing import Generator
from .config import Config


class ApifyIngestion:
    """Multi-platform social media data ingestion via Apify."""

    # Apify Actor IDs for different platforms
    ACTORS = {
        "reddit": "trudax/reddit-scraper",
        "twitter": "apidojo/tweet-scraper",
        "tiktok": "clockworks/tiktok-scraper",
    }

    def __init__(self):
        self.client = ApifyClient(Config.APIFY_API_TOKEN)

    def fetch_reddit(
        self,
        subreddits: list[str] | None = None,
        search_query: str | None = None,
        limit: int = 100,
        sort: str = "top",
    ) -> Generator[dict, None, None]:
        """Fetch Reddit posts via Apify Reddit Scraper."""
        run_input = {
            "maxItems": limit,
            "sort": sort,
            "time": "year",
        }

        if subreddits:
            run_input["startUrls"] = [
                {"url": f"https://www.reddit.com/r/{sub}/"} for sub in subreddits
            ]

        if search_query:
            if subreddits:
                run_input["startUrls"] = [
                    {"url": f"https://www.reddit.com/r/{sub}/search/?q={search_query}&restrict_sr=1"}
                    for sub in subreddits
                ]
            else:
                run_input["startUrls"] = [
                    {"url": f"https://www.reddit.com/search/?q={search_query}"}
                ]

        print(f"Starting Apify Reddit scraper...")
        run = self.client.actor(self.ACTORS["reddit"]).call(run_input=run_input)

        for item in self.client.dataset(run["defaultDatasetId"]).iterate_items():
            yield self._normalize_reddit_post(item)

    def fetch_twitter(
        self,
        search_query: str,
        limit: int = 100,
    ) -> Generator[dict, None, None]:
        """Fetch Twitter/X posts via Apify Tweet Scraper."""
        run_input = {
            "searchTerms": [search_query],
            "maxTweets": limit,
            "sort": "Latest",
        }

        print(f"Starting Apify Twitter scraper...")
        run = self.client.actor(self.ACTORS["twitter"]).call(run_input=run_input)

        for item in self.client.dataset(run["defaultDatasetId"]).iterate_items():
            yield self._normalize_twitter_post(item)

    def fetch_tiktok(
        self,
        search_query: str,
        limit: int = 100,
    ) -> Generator[dict, None, None]:
        """Fetch TikTok posts via Apify TikTok Scraper."""
        run_input = {
            "searchQueries": [search_query],
            "resultsPerPage": limit,
        }

        print(f"Starting Apify TikTok scraper...")
        run = self.client.actor(self.ACTORS["tiktok"]).call(run_input=run_input)

        for item in self.client.dataset(run["defaultDatasetId"]).iterate_items():
            yield self._normalize_tiktok_post(item)

    def _normalize_reddit_post(self, item: dict) -> dict:
        """Normalize Reddit post to common schema."""
        created_at = item.get("createdAt") or item.get("created_utc")
        if isinstance(created_at, (int, float)):
            created_at = datetime.utcfromtimestamp(created_at).isoformat()

        title = item.get("title", "")
        body = item.get("body") or item.get("selftext") or ""
        content = f"{title}\n\n{body}".strip()

        return {
            "id": item.get("id", ""),
            "content": content,
            "title": title,
            "text": body,
            "score": item.get("score") or item.get("upVotes", 0),
            "num_comments": item.get("numberOfComments") or item.get("num_comments", 0),
            "created_utc": created_at,
            "url": item.get("url", ""),
            "metadata": {
                "source": "reddit",
                "platform": "reddit",
                "subreddit": item.get("subreddit") or item.get("communityName", ""),
                "timestamp": created_at,
                "score": item.get("score") or item.get("upVotes", 0),
                "engagement": item.get("numberOfComments") or item.get("num_comments", 0),
                "author": item.get("author") or item.get("username", ""),
            },
        }

    def _normalize_twitter_post(self, item: dict) -> dict:
        """Normalize Twitter post to common schema."""
        created_at = item.get("createdAt", "")

        return {
            "id": item.get("id", ""),
            "content": item.get("text") or item.get("full_text", ""),
            "title": "",
            "text": item.get("text") or item.get("full_text", ""),
            "score": item.get("likeCount") or item.get("favorite_count", 0),
            "num_comments": item.get("replyCount") or item.get("reply_count", 0),
            "created_utc": created_at,
            "url": item.get("url", ""),
            "metadata": {
                "source": "twitter",
                "platform": "twitter",
                "timestamp": created_at,
                "score": item.get("likeCount") or item.get("favorite_count", 0),
                "engagement": (
                    (item.get("replyCount") or 0) +
                    (item.get("retweetCount") or 0) +
                    (item.get("likeCount") or 0)
                ),
                "author": item.get("author", {}).get("userName", ""),
                "retweets": item.get("retweetCount", 0),
            },
        }

    def _normalize_tiktok_post(self, item: dict) -> dict:
        """Normalize TikTok post to common schema."""
        created_at = item.get("createTime", "")
        if isinstance(created_at, (int, float)):
            created_at = datetime.utcfromtimestamp(created_at).isoformat()

        return {
            "id": item.get("id", ""),
            "content": item.get("text") or item.get("desc", ""),
            "title": "",
            "text": item.get("text") or item.get("desc", ""),
            "score": item.get("diggCount") or item.get("stats", {}).get("diggCount", 0),
            "num_comments": item.get("commentCount") or item.get("stats", {}).get("commentCount", 0),
            "created_utc": created_at,
            "url": item.get("webVideoUrl", ""),
            "metadata": {
                "source": "tiktok",
                "platform": "tiktok",
                "timestamp": created_at,
                "score": item.get("diggCount") or item.get("stats", {}).get("diggCount", 0),
                "engagement": (
                    (item.get("diggCount") or 0) +
                    (item.get("commentCount") or 0) +
                    (item.get("shareCount") or 0)
                ),
                "author": item.get("authorMeta", {}).get("name", ""),
                "views": item.get("playCount") or item.get("stats", {}).get("playCount", 0),
            },
        }
