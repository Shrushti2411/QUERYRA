"""Token counting abstractions with configurable tokenizer and heuristic fallback."""

from abc import ABC, abstractmethod
from collections.abc import Callable
import math
import re


class TokenCounter(ABC):
    """Interface for counting tokens so model tokenizers can plug in cleanly."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier of the tokenizer/estimator in use."""

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Return the estimated or exact number of tokens in `text`."""


class CallableTokenCounter(TokenCounter):
    """Adapter for an external tokenizer function (e.g., HuggingFace or tiktoken).

    Accepts any callable that maps a string to a sequence of token IDs or subwords.
    """

    def __init__(
        self,
        tokenize_fn: Callable[[str], list[int] | list[str]],
        tokenizer_name: str = "custom_tokenizer",
    ) -> None:
        self._tokenize_fn = tokenize_fn
        self._name = tokenizer_name

    @property
    def name(self) -> str:
        return self._name

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self._tokenize_fn(text))


class HeuristicTokenCounter(TokenCounter):
    """Dependency-free fallback token estimator when no model tokenizer is loaded.

    Approximation formula:
    Splits on whitespace into words/tokens and estimates ceil(len(word) / 4)
    subword pieces per whitespace-delimited token (minimum 1 per token).
    Short common words ("the", "of") count as ~1 token, while longer technical
    or legal terms ("indemnification") and unspaced strings scale proportionally.
    """

    _WHITESPACE_TOKEN_RE = re.compile(r"\S+")

    @property
    def name(self) -> str:
        return "heuristic_chars_per_token_v1"

    def count_tokens(self, text: str) -> int:
        if not text or not text.strip():
            return 0
        pieces = self._WHITESPACE_TOKEN_RE.findall(text)
        return sum(max(1, math.ceil(len(piece) / 4)) for piece in pieces)
