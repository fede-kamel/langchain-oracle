# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/

"""Translate OCI Generative AI errors into LangChain's standard model exceptions.

``langchain-core`` defines one exception type per failure condition
(``ModelRateLimitError``, ``ContextOverflowError``, ...) so that middleware can
decide whether to retry, fall back or summarise without knowing the provider.

The translated exceptions also inherit from the error type that was raised
before (``oci.exceptions.ServiceError``, or the ``TransientServiceError``
subtype the SDK raises for failures its circuit breaker counts as transient,
on the sync paths; :class:`~langchain_oci.common.async_support.OCIAsyncRequestError`
on the async ones), so existing ``except`` clauses and attribute access keep
working, and ``args`` carries the same details as the original error.

``langchain-core`` releases that predate the standard exceptions are still
supported: there the original error is raised unchanged.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterator, NoReturn, Optional, Tuple, Type

import langchain_core.exceptions as _core_exceptions
from oci.exceptions import ServiceError

from langchain_oci.common.async_support import OCIAsyncRequestError

# Messages OCI Generative AI returns (HTTP 400) when the input does not fit the
# model's context window, as observed per model family:
#   OpenAI: "This model's maximum context length is N tokens. However, ..."
#           "Input tokens exceed the configured limit of N tokens."
#           (both with code "context_length_exceeded")
#   Google: "The input token count exceeds the maximum number of tokens allowed"
#   Cohere: "too many tokens: size limit exceeded by N tokens."
_CONTEXT_OVERFLOW_PATTERN = re.compile(
    r"context_length_exceeded"
    r"|maximum context length"
    r"|input tokens exceed"
    r"|input token count exceeds"
    r"|too many tokens",
    re.IGNORECASE,
)

_translated_types: Dict[Tuple[type, type], type] = {}


def _standard_error(name: str) -> Optional[Type[Exception]]:
    """Return a standard exception class, or None on older langchain-core."""
    return getattr(_core_exceptions, name, None)


def _standard_error_for(status: Any, text: str) -> Optional[Type[Exception]]:
    """Pick the standard exception for an HTTP status and error text."""
    if not isinstance(status, int):
        return None
    if status == 400:
        if _CONTEXT_OVERFLOW_PATTERN.search(text or ""):
            overflow = _standard_error("ContextOverflowError")
            if overflow is not None:
                return overflow
        return _standard_error("ModelInvalidRequestError")
    if status == 401:
        return _standard_error("ModelAuthenticationError")
    if status == 403:
        return _standard_error("ModelPermissionDeniedError")
    if status == 404:
        # OCI also answers 404 when the caller is not authorized for the
        # resource ("Authorization failed or requested resource not found").
        return _standard_error("ModelNotFoundError")
    if status == 429:
        return _standard_error("ModelRateLimitError")
    if status >= 500:
        return _standard_error("ModelAPIError")
    return None


def _service_error_text(error: ServiceError) -> str:
    """Collect the text that identifies the condition of a ``ServiceError``.

    The SDK sets ``code`` and ``message`` from the top level of the response
    body. OpenAI-style bodies nest them under ``"error"`` instead, so the top
    level is empty and the details live in ``error.args[0]["error"]``. Both
    places are read; nothing else from ``args[0]`` (the request endpoint,
    the operation name, the troubleshooting tips) takes part.
    """
    details = error.args[0] if error.args else None
    return _error_details_text(
        details if isinstance(details, dict) else {},
        code=error.code,
        message=error.message,
    )


def _async_error_text(error: OCIAsyncRequestError) -> str:
    """Collect the text that identifies the condition of an async error.

    ``body`` is the response body on the aiohttp transport and, on the
    native transport, the ``ServiceError`` details serialised by
    ``_service_error_body``. A JSON body is read like a ``ServiceError``
    (``code``, ``message`` and the nested OpenAI-style ``error``), so the
    request metadata it also carries cannot be mistaken for the service's
    message. A body that is not JSON is used as it is.
    """
    try:
        details = json.loads(error.body) if error.body else None
    except ValueError:
        details = None
    if isinstance(details, dict):
        return _error_details_text(details)
    return error.body or ""


def _error_details_text(
    details: Dict[str, Any], code: Any = None, message: Any = None
) -> str:
    """Join the code, message and nested error fields of an error body."""
    parts = [
        str(code if code is not None else details.get("code") or ""),
        str(message if message is not None else details.get("message") or ""),
    ]
    parts.extend(_nested_error_text(details.get("error")))
    return " ".join(part for part in parts if part)


def _nested_error_text(nested: Any) -> Iterator[str]:
    if isinstance(nested, str):
        yield nested
    elif isinstance(nested, dict):
        for key in ("code", "type", "param", "message"):
            value = nested.get(key)
            if isinstance(value, str):
                yield value


def _translated_type(original: type, standard: type) -> type:
    """Build (once) a class that is both the original and the standard error.

    ``original`` is the concrete type that was raised, so a
    ``TransientServiceError`` stays one and callers that catch it to apply
    their own retry policy still see a translated 429 or 5xx.
    """
    key = (original, standard)
    if key not in _translated_types:
        if original is OCIAsyncRequestError:
            prefix = "OCIAsync"
        elif original is ServiceError:
            prefix = "OCI"
        else:
            name = original.__name__
            if name.endswith("ServiceError"):
                name = name[: -len("ServiceError")]
            prefix = f"OCI{name}"
        _translated_types[key] = type(
            f"{prefix}{standard.__name__}",
            (original, standard),
            {"__module__": __name__, "__doc__": standard.__doc__},
        )
    return _translated_types[key]


def _clone_as(error: BaseException, translated_type: type) -> Optional[BaseException]:
    """Return ``error`` as an instance of ``translated_type``, state included.

    The instance is created without running ``__init__``: a custom
    ``ServiceError`` subtype may need constructor arguments this module
    cannot know, and the state is already there. ``args`` and every
    instance attribute (``status``, ``code``, ``headers``, ``message``,
    ``body`` and whatever the subtype added) are copied over, so ``str()``,
    attribute access and ``except`` clauses see exactly what they saw before.
    Returns ``None`` when the copy is not possible, so the caller can fall
    back to the original error.
    """
    try:
        translated = translated_type.__new__(translated_type, *error.args)
        translated.args = error.args
        translated.__dict__.update(error.__dict__)
    except Exception:
        return None
    return translated


def translate_oci_error(error: BaseException) -> BaseException:
    """Return the standard-exception form of an OCI error.

    The result is an instance of both the original error type and the matching
    ``langchain_core.exceptions.ModelError`` subclass, with the original
    error's state. ``error`` itself is returned when it is not an OCI request
    error, when its status has no standard counterpart, when the installed
    ``langchain-core`` does not define the standard exceptions, or when its
    type cannot be combined with the standard one.
    """
    model_error = _standard_error("ModelError")
    if model_error is None or isinstance(error, model_error):
        return error

    if isinstance(error, ServiceError):
        standard = _standard_error_for(error.status, _service_error_text(error))
    elif isinstance(error, OCIAsyncRequestError):
        standard = _standard_error_for(error.status, _async_error_text(error))
    else:
        return error
    if standard is None:
        return error

    try:
        translated_type = _translated_type(type(error), standard)
    except TypeError:
        return error
    return _clone_as(error, translated_type) or error


def raise_translated(error: BaseException) -> NoReturn:
    """Raise the standard-exception form of ``error``.

    Call from inside the ``except`` block that caught ``error``: an error with
    no standard counterpart is re-raised as is.
    """
    translated = translate_oci_error(error)
    if translated is error:
        raise error
    raise translated from error
