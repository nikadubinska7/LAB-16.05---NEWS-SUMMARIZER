"""Main application entry point."""

import asyncio
import sys

from summarizer import AsyncNewsSummarizer, NewsSummarizer


def main():
    """Run the news summarizer application."""
    print("=" * 80)
    print("NEWS SUMMARIZER - Multi-Provider Edition")
    print("=" * 80)

    category = input(
        "\nEnter news category "
        "(technology/business/health/general/science/sports): "
    ).strip()

    if not category:
        category = "technology"

    num_articles_input = input("How many articles to process? (1-10): ").strip()

    try:
        num_articles = int(num_articles_input)
        num_articles = max(1, min(10, num_articles))
    except ValueError:
        num_articles = 3

    use_async = input("Use async processing? (y/n): ").strip().lower() == "y"

    print(f"\nFetching {num_articles} articles from category: {category}")

    try:
        if use_async:
            summarizer = AsyncNewsSummarizer()

            articles = summarizer.news_api.fetch_top_headlines(
                category=category,
                max_articles=num_articles,
            )

            if not articles:
                print("No articles fetched. Try another category or check NewsAPI.")
                return

            print(f"\nProcessing {len(articles)} articles concurrently...")

            results = asyncio.run(
                summarizer.process_articles_async(
                    articles,
                    max_concurrent=3,
                )
            )

            summarizer.generate_report(results)

        else:
            summarizer = NewsSummarizer()

            articles = summarizer.news_api.fetch_top_headlines(
                category=category,
                max_articles=num_articles,
            )

            if not articles:
                print("No articles fetched. Try another category or check NewsAPI.")
                return

            print(f"\nProcessing {len(articles)} articles...")

            results = summarizer.process_articles(articles)
            summarizer.generate_report(results)

        print("\n✓ Processing complete.")

    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")
        sys.exit(0)

    except Exception as error:
        print(f"\n✗ Error: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()