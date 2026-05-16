"""Unit tests for the news summarizer."""

from unittest.mock import Mock, patch

import pytest

from news_api import NewsAPI
from llm_providers import CostTracker, LLMProviders, count_tokens
from summarizer import NewsSummarizer


class TestCostTracker:
    """Test cost tracking functionality."""

    def test_track_request(self):
        """Test tracking one API request."""
        tracker = CostTracker()

        cost = tracker.track_request(
            provider="openai",
            model="gpt-4o-mini",
            input_tokens=100,
            output_tokens=500,
        )

        assert cost > 0
        assert tracker.total_cost == cost
        assert len(tracker.requests) == 1

    def test_get_summary(self):
        """Test cost summary generation."""
        tracker = CostTracker()

        tracker.track_request(
            provider="openai",
            model="gpt-4o-mini",
            input_tokens=100,
            output_tokens=200,
        )

        tracker.track_request(
            provider="anthropic",
            model="claude-sonnet-4-6",
            input_tokens=150,
            output_tokens=300,
        )

        summary = tracker.get_summary()

        assert summary["total_requests"] == 2
        assert summary["total_cost"] > 0
        assert summary["total_input_tokens"] == 250
        assert summary["total_output_tokens"] == 500

    def test_budget_check_passes_when_under_budget(self):
        """Test that budget check passes when cost is low."""
        tracker = CostTracker()

        tracker.track_request(
            provider="openai",
            model="gpt-4o-mini",
            input_tokens=100,
            output_tokens=100,
        )

        tracker.check_budget(10.00)

    def test_budget_check_raises_when_exceeded(self):
        """Test that budget check fails when budget is exceeded."""
        tracker = CostTracker()
        tracker.total_cost = 15.00

        with pytest.raises(Exception, match="budget.*exceeded"):
            tracker.check_budget(10.00)


class TestTokenCounting:
    """Test token counting."""

    def test_count_tokens(self):
        """Test token counting returns a positive number."""
        text = "Hello, how are you?"
        count = count_tokens(text)

        assert count > 0
        assert count < len(text)

    def test_count_tokens_empty_text(self):
        """Test token counting for empty text."""
        assert count_tokens("") == 0


class TestNewsAPI:
    """Test NewsAPI integration."""

    @patch("news_api.requests.get")
    def test_fetch_top_headlines(self, mock_get):
        """Test successful headline fetching."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "status": "ok",
            "articles": [
                {
                    "title": "Test Article",
                    "description": "Test description",
                    "content": "Test content",
                    "url": "https://example.com",
                    "source": {"name": "Test Source"},
                    "publishedAt": "2026-01-19T10:00:00Z",
                }
            ],
        }

        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        api = NewsAPI()
        articles = api.fetch_top_headlines(max_articles=1)

        assert len(articles) == 1
        assert articles[0]["title"] == "Test Article"
        assert articles[0]["source"] == "Test Source"
        assert articles[0]["url"] == "https://example.com"

    @patch("news_api.requests.get")
    def test_fetch_top_headlines_handles_request_error(self, mock_get):
        """Test NewsAPI failure returns an empty list."""
        mock_get.side_effect = Exception("API failed")

        api = NewsAPI()
        articles = api.fetch_top_headlines(max_articles=1)

        assert articles == []


class TestLLMProviders:
    """Test LLM provider logic."""

    @patch("llm_providers.OpenAI")
    @patch("llm_providers.Anthropic")
    def test_ask_openai(self, mock_anthropic_class, mock_openai_class):
        """Test OpenAI request handling."""
        mock_client = Mock()

        mock_response = Mock()
        mock_response.choices = [
            Mock(
                message=Mock(
                    content="Test OpenAI response",
                )
            )
        ]

        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_class.return_value = mock_client

        providers = LLMProviders()
        providers.openai_client = mock_client

        response = providers.ask_openai("Test prompt")

        assert response == "Test OpenAI response"
        assert mock_client.chat.completions.create.called

    @patch("llm_providers.OpenAI")
    @patch("llm_providers.Anthropic")
    def test_ask_anthropic(self, mock_anthropic_class, mock_openai_class):
        """Test Anthropic request handling."""
        mock_client = Mock()

        mock_response = Mock()
        mock_response.content = [Mock(text="Test Anthropic response")]

        mock_client.messages.create.return_value = mock_response
        mock_anthropic_class.return_value = mock_client

        providers = LLMProviders()
        providers.anthropic_client = mock_client

        response = providers.ask_anthropic("Test prompt")

        assert response == "Test Anthropic response"
        assert mock_client.messages.create.called

    @patch.object(LLMProviders, "ask_openai")
    @patch.object(LLMProviders, "ask_anthropic")
    def test_ask_with_fallback_uses_openai_first(
        self,
        mock_anthropic,
        mock_openai,
    ):
        """Test fallback method uses OpenAI when it succeeds."""
        mock_openai.return_value = "OpenAI response"

        providers = LLMProviders()
        result = providers.ask_with_fallback("Test prompt", primary="openai")

        assert result["provider"] == "openai"
        assert result["response"] == "OpenAI response"
        assert mock_openai.called
        assert not mock_anthropic.called

    @patch.object(LLMProviders, "ask_openai")
    @patch.object(LLMProviders, "ask_anthropic")
    def test_ask_with_fallback_uses_anthropic_after_openai_failure(
        self,
        mock_anthropic,
        mock_openai,
    ):
        """Test fallback method uses Anthropic if OpenAI fails."""
        mock_openai.side_effect = Exception("OpenAI failed")
        mock_anthropic.return_value = "Anthropic fallback response"

        providers = LLMProviders()
        result = providers.ask_with_fallback("Test prompt", primary="openai")

        assert result["provider"] == "anthropic"
        assert result["response"] == "Anthropic fallback response"
        assert mock_openai.called
        assert mock_anthropic.called


class TestNewsSummarizer:
    """Test news summarizer workflow."""

    def test_initialization(self):
        """Test summarizer initialization."""
        summarizer = NewsSummarizer()

        assert summarizer.news_api is not None
        assert summarizer.llm_providers is not None

    @patch.object(LLMProviders, "ask_openai")
    @patch.object(LLMProviders, "ask_anthropic")
    def test_summarize_article(self, mock_anthropic, mock_openai):
        """Test summarizing one article."""
        mock_openai.return_value = "Test summary"
        mock_anthropic.return_value = "Positive sentiment"

        summarizer = NewsSummarizer()

        article = {
            "title": "Test Article",
            "description": "Test description",
            "content": "Test content",
            "url": "https://example.com",
            "source": "Test Source",
            "published_at": "2026-01-19T10:00:00Z",
        }

        result = summarizer.summarize_article(article)

        assert result["title"] == "Test Article"
        assert result["summary"] == "Test summary"
        assert result["sentiment"] == "Positive sentiment"
        assert mock_openai.called
        assert mock_anthropic.called

    @patch.object(LLMProviders, "ask_openai")
    @patch.object(LLMProviders, "ask_anthropic")
    def test_summarize_article_handles_none_content(
        self,
        mock_anthropic,
        mock_openai,
    ):
        """Test summarizer handles articles with missing content."""
        mock_openai.return_value = "Summary despite missing content"
        mock_anthropic.return_value = "Neutral sentiment"

        summarizer = NewsSummarizer()

        article = {
            "title": "Article With Missing Content",
            "description": None,
            "content": None,
            "url": "https://example.com",
            "source": "Test Source",
            "published_at": None,
        }

        result = summarizer.summarize_article(article)

        assert result["title"] == "Article With Missing Content"
        assert result["published_at"] == "Unknown date"
        assert result["summary"] == "Summary despite missing content"
        assert result["sentiment"] == "Neutral sentiment"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])