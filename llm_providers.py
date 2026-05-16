"""LLM provider integration with fallback support."""

import time

import tiktoken
from anthropic import Anthropic
from openai import OpenAI

from config import Config


# Pricing per 1 million tokens.
# Update gpt-5.4-mini pricing if your provider/instructor gives exact rates.
PRICING = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},

    "claude-sonnet-4-6": {"input": 3.00, "output": 15.00},
}

DEFAULT_PRICING = {"input": 3.00, "output": 15.00}


class CostTracker:
    """Track estimated API costs across providers."""

    def __init__(self):
        """Initialize total cost and request history."""
        self.total_cost = 0.0
        self.requests = []

    def track_request(self, provider, model, input_tokens, output_tokens):
        """
        Track one API request and estimate its cost.

        Args:
            provider: Provider name, such as openai or anthropic.
            model: Model name used for the request.
            input_tokens: Estimated number of input tokens.
            output_tokens: Estimated number of output tokens.

        Returns:
            Estimated cost for this request.
        """
        pricing = PRICING.get(model, DEFAULT_PRICING)

        input_cost = (input_tokens / 1_000_000) * pricing["input"]
        output_cost = (output_tokens / 1_000_000) * pricing["output"]
        cost = input_cost + output_cost

        self.total_cost += cost

        self.requests.append(
            {
                "provider": provider,
                "model": model,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost": cost,
            }
        )

        return cost

    def get_summary(self):
        """Return a cost and token usage summary."""
        total_input = sum(request["input_tokens"] for request in self.requests)
        total_output = sum(request["output_tokens"] for request in self.requests)

        return {
            "total_requests": len(self.requests),
            "total_cost": self.total_cost,
            "total_input_tokens": total_input,
            "total_output_tokens": total_output,
            "average_cost": self.total_cost / max(len(self.requests), 1),
        }

    def check_budget(self, daily_budget):
        """
        Check whether estimated usage is still within the daily budget.

        Args:
            daily_budget: Maximum allowed estimated cost.
        """
        if self.total_cost >= daily_budget:
            raise Exception(
                f"Daily budget of ${daily_budget:.2f} exceeded. "
                f"Current estimated cost: ${self.total_cost:.2f}"
            )

        percent_used = (self.total_cost / daily_budget) * 100

        if percent_used >= 90:
            print(f"Warning: {percent_used:.1f}% of daily budget used.")


def count_tokens(text, model=None):
    """
    Estimate token count for a text string.

    Args:
        text: Text to count.
        model: Optional model name.

    Returns:
        Estimated number of tokens.
    """
    if not text:
        return 0

    try:
        if model:
            encoding = tiktoken.encoding_for_model(model)
        else:
            encoding = tiktoken.get_encoding("cl100k_base")

        return len(encoding.encode(text))

    except Exception:
        # Fallback estimate: roughly 4 characters per token.
        return max(1, len(text) // 4)


class LLMProviders:
    """Manage OpenAI and Anthropic calls with fallback support."""

    def __init__(self):
        """Initialize API clients, cost tracker, and rate limit settings."""
        self.openai_client = OpenAI(api_key=Config.OPENAI_API_KEY)
        self.anthropic_client = Anthropic(api_key=Config.ANTHROPIC_API_KEY)

        self.cost_tracker = CostTracker()

        self.openai_last_call = 0
        self.anthropic_last_call = 0

        self.openai_interval = 60.0 / Config.OPENAI_RPM
        self.anthropic_interval = 60.0 / Config.ANTHROPIC_RPM

    def _wait_openai(self):
        """Apply simple OpenAI rate limiting."""
        elapsed = time.time() - self.openai_last_call

        if elapsed < self.openai_interval:
            time.sleep(self.openai_interval - elapsed)

        self.openai_last_call = time.time()

    def _wait_anthropic(self):
        """Apply simple Anthropic rate limiting."""
        elapsed = time.time() - self.anthropic_last_call

        if elapsed < self.anthropic_interval:
            time.sleep(self.anthropic_interval - elapsed)

        self.anthropic_last_call = time.time()

    def ask_openai(self, prompt, model=None):
        """
        Send a prompt to OpenAI.

        Args:
            prompt: User prompt.
            model: Optional OpenAI model override.

        Returns:
            Text response from OpenAI.
        """
        if model is None:
            model = Config.OPENAI_MODEL

        self._wait_openai()

        input_tokens = count_tokens(prompt, model)

        response = self.openai_client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        )

        output_text = response.choices[0].message.content or ""
        output_tokens = count_tokens(output_text, model)

        self.cost_tracker.track_request(
            provider="openai",
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        self.cost_tracker.check_budget(Config.DAILY_BUDGET)

        return output_text

    def ask_anthropic(self, prompt, model=None):
        """
        Send a prompt to Anthropic.

        Args:
            prompt: User prompt.
            model: Optional Anthropic model override.

        Returns:
            Text response from Anthropic.
        """
        if model is None:
            model = Config.ANTHROPIC_MODEL

        self._wait_anthropic()

        input_tokens = count_tokens(prompt, model)

        response = self.anthropic_client.messages.create(
            model=model,
            max_tokens=1024,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        )

        output_text = response.content[0].text or ""
        output_tokens = count_tokens(output_text, model)

        self.cost_tracker.track_request(
            provider="anthropic",
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        self.cost_tracker.check_budget(Config.DAILY_BUDGET)

        return output_text

    def ask_with_fallback(self, prompt, primary="openai"):
        """
        Ask one provider first, then fallback to the other if it fails.

        Args:
            prompt: Prompt to send.
            primary: Primary provider, either openai or anthropic.

        Returns:
            Dictionary containing provider used and response.
        """
        try:
            if primary == "openai":
                print("Trying OpenAI as primary provider...")
                response = self.ask_openai(prompt)
                return {"provider": "openai", "response": response}

            print("Trying Anthropic as primary provider...")
            response = self.ask_anthropic(prompt)
            return {"provider": "anthropic", "response": response}

        except Exception as primary_error:
            print(f"Primary provider failed: {primary_error}")
            print("Trying fallback provider...")

            try:
                if primary == "openai":
                    response = self.ask_anthropic(prompt)
                    return {"provider": "anthropic", "response": response}

                response = self.ask_openai(prompt)
                return {"provider": "openai", "response": response}

            except Exception as fallback_error:
                print(f"Fallback provider also failed: {fallback_error}")
                raise Exception("All LLM providers failed.") from fallback_error


if __name__ == "__main__":
    providers = LLMProviders()

    print("Testing OpenAI:")
    openai_response = providers.ask_openai(
        "What is Python? Answer in one sentence."
    )
    print(f"Response: {openai_response}\n")

    print("Testing Anthropic:")
    anthropic_response = providers.ask_anthropic(
        "What is Python? Answer in one sentence."
    )
    print(f"Response: {anthropic_response}\n")

    print("Testing fallback:")
    fallback_result = providers.ask_with_fallback(
        "What is machine learning? Answer in one sentence."
    )
    print(f"Provider used: {fallback_result['provider']}")
    print(f"Response: {fallback_result['response']}\n")

    summary = providers.cost_tracker.get_summary()

    print("Cost summary:")
    print(f"Total requests: {summary['total_requests']}")
    print(f"Total cost: ${summary['total_cost']:.6f}")
    print(f"Input tokens: {summary['total_input_tokens']}")
    print(f"Output tokens: {summary['total_output_tokens']}")