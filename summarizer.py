"""News summarizer with multi-provider support."""

import asyncio

from news_api import NewsAPI
from llm_providers import LLMProviders


class NewsSummarizer:
    """Summarize news articles using multiple LLM providers."""

    def __init__(self):
        """Initialize NewsAPI and LLM provider clients."""
        self.news_api = NewsAPI()
        self.llm_providers = LLMProviders()

    def summarize_article(self, article):
        """
        Summarize one article and analyze its sentiment.

        Args:
            article: Article dictionary from NewsAPI.

        Returns:
            Dictionary with article metadata, summary, and sentiment.
        """
        title = article.get("title") or "No title available"
        description = article.get("description") or "No description available"
        content = article.get("content") or "No content available"

        print(f"\nProcessing: {title[:60]}...")

        article_text = f"""
Title: {title}
Description: {description}
Content: {content[:500]}
"""

        summary_prompt = f"""
Summarize this news article in 2-3 clear sentences.

Article:
{article_text}
"""

        try:
            print("  → Summarizing with OpenAI...")
            summary = self.llm_providers.ask_openai(summary_prompt)
            print("  ✓ Summary generated")

        except Exception as error:
            print(f"  ✗ OpenAI summarization failed: {error}")
            print("  → Falling back to Anthropic for summary...")
            summary = self.llm_providers.ask_anthropic(summary_prompt)

        sentiment_prompt = f"""
Analyze the sentiment of this news summary.

Summary:
{summary}

Return:
- Overall sentiment: positive, negative, or neutral
- Confidence: 0-100%
- Key emotional tone

Keep the answer concise.
"""

        try:
            print("  → Analyzing sentiment with Anthropic...")
            sentiment = self.llm_providers.ask_anthropic(sentiment_prompt)
            print("  ✓ Sentiment analyzed")

        except Exception as error:
            print(f"  ✗ Anthropic sentiment analysis failed: {error}")
            sentiment = "Unable to analyze sentiment."

        return {
            "title": title,
            "source": article.get("source") or "Unknown source",
            "url": article.get("url") or "No URL available",
            "summary": summary,
            "sentiment": sentiment,
            "published_at": article.get("published_at") or "Unknown date",
        }

    def process_articles(self, articles):
        """
        Process several articles one by one.

        Args:
            articles: List of article dictionaries.

        Returns:
            List of processed article results.
        """
        results = []

        for article in articles:
            try:
                result = self.summarize_article(article)
                results.append(result)

            except Exception as error:
                print(f"✗ Failed to process article: {error}")

        return results

    def generate_report(self, results):
        """
        Print a final report with summaries, sentiments, and cost usage.

        Args:
            results: List of processed article dictionaries.
        """
        print("\n" + "=" * 80)
        print("NEWS SUMMARY REPORT")
        print("=" * 80)

        for index, result in enumerate(results, start=1):
            print(f"\n{index}. {result['title']}")
            print(
                f"   Source: {result['source']} | "
                f"Published: {result['published_at']}"
            )
            print(f"   URL: {result['url']}")

            print("\n   SUMMARY:")
            print(f"   {result['summary']}")

            print("\n   SENTIMENT:")
            print(f"   {result['sentiment']}")

            print(f"\n   {'-' * 76}")

        cost_summary = self.llm_providers.cost_tracker.get_summary()

        print("\n" + "=" * 80)
        print("COST SUMMARY")
        print("=" * 80)
        print(f"Total requests: {cost_summary['total_requests']}")
        print(f"Total cost: ${cost_summary['total_cost']:.6f}")
        print(
            "Total tokens: "
            f"{cost_summary['total_input_tokens'] + cost_summary['total_output_tokens']:,}"
        )
        print(f"  Input: {cost_summary['total_input_tokens']:,}")
        print(f"  Output: {cost_summary['total_output_tokens']:,}")
        print(f"Average cost per request: ${cost_summary['average_cost']:.6f}")
        print("=" * 80)


class AsyncNewsSummarizer(NewsSummarizer):
    """Async version for processing multiple articles concurrently."""

    async def summarize_article_async(self, article):
        """
        Process one article asynchronously.

        The LLM SDK calls are synchronous, so this runs the existing
        summarize_article method in a separate thread.
        """
        return await asyncio.to_thread(self.summarize_article, article)

    async def process_articles_async(self, articles, max_concurrent=3):
        """
        Process multiple articles concurrently.

        Args:
            articles: List of article dictionaries.
            max_concurrent: Maximum number of articles processed at once.

        Returns:
            List of successful processing results.
        """
        semaphore = asyncio.Semaphore(max_concurrent)

        async def process_with_limit(article):
            async with semaphore:
                return await self.summarize_article_async(article)

        tasks = [process_with_limit(article) for article in articles]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        valid_results = []

        for result in results:
            if isinstance(result, Exception):
                print(f"✗ Async article processing failed: {result}")
            else:
                valid_results.append(result)

        return valid_results


async def test_async():
    """Test async article processing."""
    summarizer = AsyncNewsSummarizer()

    print("Fetching news articles...")
    articles = summarizer.news_api.fetch_top_headlines(
        category="technology",
        max_articles=5,
    )

    if not articles:
        print("No articles fetched. Check your NewsAPI key or category.")
        return

    print(f"\nProcessing {len(articles)} articles concurrently...")
    results = await summarizer.process_articles_async(
        articles,
        max_concurrent=3,
    )

    summarizer.generate_report(results)


if __name__ == "__main__":
    asyncio.run(test_async())

    # To test async instead, replace the full block above with:
    # asyncio.run(test_async())