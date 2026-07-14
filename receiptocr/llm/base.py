"""Abstract base for LLM / AI extraction backends.

Every concrete provider must import its own SDK **only inside its own
file**.  The rest of the codebase interacts exclusively with this ABC.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, ClassVar

from receiptocr.config import ReceiptConfig
from receiptocr.models.receipt import ReceiptStructure


class LLMProvider(ABC):
    """Abstract base for LLM-powered receipt extraction.

    Implementations consume a :class:`ReceiptStructure` and return a
    flat dictionary of extracted fields.
    """

    _registry: ClassVar[dict[str, type[LLMProvider]]] = {}

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def name(self) -> str:
        """Short machine-readable identifier, e.g. ``"openai"``."""
        ...

    @property
    def version(self) -> str | None:
        """Library version of the underlying SDK, if available."""
        return None

    @abstractmethod
    def extract(
        self,
        receipt_structure: ReceiptStructure,
        config: ReceiptConfig,
    ) -> dict[str, Any]:
        """Extract structured receipt data from the reconstructed layout.

        Parameters
        ----------
        receipt_structure:
            The spatially-organised receipt from the reconstruction stage.
        config:
            Pipeline configuration (provider, model, etc.).

        Returns
        -------
        dict[str, Any]
            A dictionary with at least keys: ``merchant``, ``date``,
            ``currency``, ``subtotal``, ``tax``, ``total``, ``items``.
            Unknown fields should be ``None``.
        """
        ...

    # ------------------------------------------------------------------
    # Registry helpers (mirrors OCRProvider pattern)
    # ------------------------------------------------------------------

    @classmethod
    def register(cls, name: str) -> Callable[[type[LLMProvider]], type[LLMProvider]]:
        """Decorator that registers an LLM provider class under *name*.

        Example::

            @LLMProvider.register("openai")
            class OpenAILLMProvider(LLMProvider):
                ...
        """

        def decorator(klass: type[LLMProvider]) -> type[LLMProvider]:
            cls._registry[name] = klass
            return klass

        return decorator

    @classmethod
    def get(cls, name: str) -> type[LLMProvider]:
        """Look up a registered LLM provider class by *name*.

        Raises
        ------
        KeyError
            If no provider is registered under *name*.
        """
        if name not in cls._registry:
            available = ", ".join(sorted(cls._registry)) or "(none)"
            raise KeyError(
                f"Unknown LLM provider {name!r}.  Available: {available}"
            )
        return cls._registry[name]

    @classmethod
    def create(cls, name: str, **kwargs: Any) -> LLMProvider:
        """Instantiate a registered LLM provider by *name*.

        Any extra keyword arguments are forwarded to the constructor.
        """
        klass = cls.get(name)
        return klass(**kwargs)
