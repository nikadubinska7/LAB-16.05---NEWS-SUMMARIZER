# News Summarizer

## Overview

This project is a production-style news summarizer built for the API and integration patterns lab. It fetches articles from NewsAPI, summarizes them with OpenAI, analyzes sentiment with Anthropic Claude, tracks estimated API costs, applies simple rate limiting, and supports fallback logic between providers.

## Features

- Fetches live news articles from NewsAPI
- Uses OpenAI GPT-4o Mini for article summaries
- Uses Anthropic Claude for sentiment analysis
- Includes fallback logic if the primary LLM provider fails
- Tracks estimated token usage and API costs
- Applies basic request rate limiting
- Supports optional async processing for multiple articles
- Includes unit tests with mocked API calls

## Project Structure

```text
.
├── .env.example          # Template for required environment variables
├── .gitignore            # Files ignored by Git
├── README.md             # Project documentation
├── lab_summary.md        # Short learning reflection
├── requirements.txt      # Python dependencies
├── config.py             # Configuration and environment loading
├── news_api.py           # NewsAPI integration
├── llm_providers.py      # OpenAI, Anthropic, fallback, and cost tracking
├── summarizer.py         # Core summarization workflow
├── test_summarizer.py    # Unit tests
└── main.py               # Interactive application entry point
```

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file based on `.env.example`:

```env
OPENAI_API_KEY=your-openai-key-here
ANTHROPIC_API_KEY=your-anthropic-key-here
NEWS_API_KEY=your-newsapi-key-here

ENVIRONMENT=development
MAX_RETRIES=3
REQUEST_TIMEOUT=30
DAILY_BUDGET=5.00
```

Validate configuration:

```bash
python config.py
```

Expected output:

```text
✓ Configuration validated for development environment
```

## How to Run

Run the main app:

```bash
python main.py
```

Example input:

```text
Enter news category (technology/business/health/general/science/sports): technology
How many articles to process? (1-10): 3
Use async processing? (y/n): y
```

## Example Output

```text
NEWS SUMMARIZER - Multi-Provider Edition

Fetching 3 articles from category: technology
✓ Fetched 3 articles from NewsAPI

Processing 3 articles concurrently...

NEWS SUMMARY REPORT

1. The perfect commuter bike? Velotric’s Discover 3 makes its case. - Ars Technica
   Source: Ars Technica | Published: 2026-05-15T11:00:44Z
   URL: https://arstechnica.com/cars/2026/05/the-perfect-commuter-bike-velotrics-discover-3-makes-its-case/

   SUMMARY:
   The article discusses Velotric's Discover 3 as an ideal commuter bike, highlighting its unique mid-motor and the latest Shimano Cues components as key features. These elements work together to enhance the bike's performance and make it a strong choice for daily commuting.

   SENTIMENT:
   Overall Sentiment: Positive
   Confidence: 92%
   Key Emotional Tone: Enthusiastic and approving

COST SUMMARY
Total requests: 6
Total cost: $0.004247
Total tokens: 1,112
```

## Testing

Run all tests:

```bash
python -m pytest test_summarizer.py -v
```

Expected result:

```text
15 passed
```

## Cost Notes

The app estimates API costs using token counts and pricing values stored in `llm_providers.py`. The current setup uses GPT-4o Mini for summaries and Claude Sonnet for sentiment analysis. OpenAI is used for the cheaper summary step, while Anthropic is used for more nuanced sentiment analysis. The app checks usage against the `DAILY_BUDGET` value from `.env`.

## Security Notes

The `.env` file must not be committed to GitHub because it contains real API keys. The repository should include `.env.example` only.

Before pushing to GitHub, confirm that `.gitignore` includes:

```gitignore
.env
.env.*
venv/
__pycache__/
*.pyc
*.pyo
*.log
.pytest_cache/
```
The .env file must not be committed to GitHub because it contains real API keys. The repository should include .env.example only.
