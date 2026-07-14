"""Abstract base for all OCR providers.

Every concrete provider must import its own SDK **only inside its own
file**.  The rest of the codebase interacts exclusively with this ABC
and the canonical :class:`~receiptocr.models.receipt.OCRTextBlock`
return type — never provider-specific objects.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, ClassVar

from PIL import Image

from receiptocr.models.receipt import OCRTextBlock


class OCRProvider(ABC):
    """Abstract base for OCR backends.

    Subclasses **must** implement :pyattr:`name` and
    :meth:`recognize`.  Use the :meth:`register` decorator to make a
    provider discoverable via :meth:`create` / :meth:`get`.
    """

    _registry: ClassVar[dict[str, type[OCRProvider]]] = {}

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def name(self) -> str:
        """Short machine-readable identifier, e.g. ``"paddle"``."""
        ...

    @property
    def version(self) -> str | None:
        """Library version of the underlying SDK, if available."""
        return None

    @abstractmethod
    def recognize(self, image: Image.Image) -> list[OCRTextBlock]:
        """Run OCR on *image* and return normalised text blocks.

        Parameters
        ----------
        image:
            An RGB ``PIL.Image.Image``.

        Returns
        -------
        list[OCRTextBlock]
            Every recognised piece of text with its confidence and
            optional bounding-box geometry.
        """
        ...

    # ------------------------------------------------------------------
    # Registry helpers
    # ------------------------------------------------------------------

    @classmethod
    def register(cls, name: str) -> Callable[[type[OCRProvider]], type[OCRProvider]]:
        """Decorator that registers a provider class under *name*.

        Example::

            @OCRProvider.register("paddle")
            class PaddleOCRProvider(OCRProvider):
                ...
        """

        def decorator(klass: type[OCRProvider]) -> type[OCRProvider]:
            cls._registry[name] = klass
            return klass

        return decorator

    @classmethod
    def get(cls, name: str) -> type[OCRProvider]:
        """Look up a registered provider class by *name*.

        Raises
        ------
        KeyError
            If no provider is registered under *name*.
        """
        if name not in cls._registry:
            available = ", ".join(sorted(cls._registry)) or "(none)"
            raise KeyError(
                f"Unknown OCR provider {name!r}.  Available: {available}"
            )
        return cls._registry[name]

    @classmethod
    def create(cls, name: str, **kwargs: Any) -> OCRProvider:
        """Instantiate a registered provider by *name*.

        Any extra keyword arguments are forwarded to the constructor.
        """
        klass = cls.get(name)
        return klass(**kwargs)
