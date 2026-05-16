"""News API integration module."""

import time
import requests

from config import Config


class NewsAPI:
    """Fetch news articles from NewsAPI."""

    def __init__(self):
        """Initialize NewsAPI client settings."""
        self.api_key = Config.NEWS_API_KEY
        self.base_url = "https://newsapi.org/v2"
        self.last_call_time = 0
        self.min_interval = 60.0 / Config.NEWS_API_RPM

    def _wait_if_needed(self):
        """Wait before calling the API if rate limiting is needed."""
        elapsed = time.time() - self.last_call_time

        if elapsed < self.min_interval:
            wait_time = self.min_interval - elapsed
            print(f"Rate limiting News API: waiting {wait_time:.2f}s...")
            time.sleep(wait_time)

        self.last_call_time = time.time()

    def fetch_top_headlines(
        self,
        category="technology",
        country="us",
        max_articles=5,
    ):
        """
        Fetch top headlines from NewsAPI.

        Args:
            category: News category, such as technology, business, or health.
            country: Two-letter country code, such as us or gb.
            max_articles: Maximum number of articles to return.

        Returns:
            A list of processed article dictionaries.
        """
        self._wait_if_needed()

        url = f"{self.base_url}/top-headlines"
        params = {
            "apiKey": self.api_key,
            "category": category,
            "country": country,
            "pageSize": max_articles,
        }

        try:
            response = requests.get(
                url,
                params=params,
                timeout=Config.REQUEST_TIMEOUT,
            )
            response.raise_for_status()
            data = response.json()

            if data.get("status") != "ok":
                raise Exception(f"News API error: {data.get('message')}")

            articles = data.get("articles", [])

            processed_articles = []

            for article in articles:
                processed_articles.append(
                    {
                        "title": article.get("title", ""),
                        "description": article.get("description", ""),
                        "content": article.get("content", ""),
                        "url": article.get("url", ""),
                        "source": article.get("source", {}).get(
                            "name",
                            "Unknown",
                        ),
                        "published_at": article.get("publishedAt", ""),
                    }
                )

            print(f"✓ Fetched {len(processed_articles)} articles from NewsAPI")
            return processed_articles

        except requests.exceptions.RequestException as error:
            print(f"✗ Error fetching news: {error}")
            return []

        except Exception as error:
            print(f"✗ NewsAPI returned an error: {error}")
            return []


if __name__ == "__main__":
    api = NewsAPI()
    articles = api.fetch_top_headlines(
        category="technology",
        max_articles=3,
    )

    for index, article in enumerate(articles, start=1):
        print(f"\n{index}. {article['title']}")
        print(f"   Source: {article['source']}")
        print(f"   URL: {article['url']}")