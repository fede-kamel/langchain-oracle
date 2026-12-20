# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/

"""Live tests for the ``reasoning_effort`` parameter on ChatOCIGenAI.

Runs against the newest live OpenAI chat model in the catalog (set
``OCI_OPENAI_MODELS`` to pin one). The lower-case LangChain value must be
accepted end to end: the OCI SDK alone rejects it client-side.
"""

import os

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from langchain_oci.chat_models import ChatOCIGenAI

from ..live_models import chat_models

_OPENAI = chat_models("openai", 1, env_var="OCI_OPENAI_MODELS")


def _llm(model_id: str, **kwargs) -> ChatOCIGenAI:
    compartment_id = os.environ.get("OCI_COMPARTMENT_ID")
    if not compartment_id:
        pytest.skip("OCI_COMPARTMENT_ID not set")
    region = os.getenv("OCI_REGION", "us-chicago-1")
    return ChatOCIGenAI(
        model_id=model_id,
        service_endpoint=f"https://inference.generativeai.{region}.oci.oraclecloud.com",
        compartment_id=compartment_id,
        auth_type=os.environ.get("OCI_AUTH_TYPE", "API_KEY"),
        auth_profile=os.environ.get("OCI_CONFIG_PROFILE", "DEFAULT"),
        auth_file_location=os.path.expanduser("~/.oci/config"),
        model_kwargs={"max_completion_tokens": 512},
        **kwargs,
    )


@pytest.mark.requires("oci")
@pytest.mark.parametrize("model_id", _OPENAI)
@pytest.mark.parametrize("effort", ["low", "MEDIUM"])
def test_constructor_reasoning_effort_is_accepted(model_id: str, effort: str) -> None:
    result = _llm(model_id, reasoning_effort=effort).invoke(
        [HumanMessage(content="Reply with the single word: ready")]
    )
    assert isinstance(result, AIMessage)
    assert isinstance(result.content, str) and result.content.strip()


@pytest.mark.requires("oci")
@pytest.mark.parametrize("model_id", _OPENAI)
def test_bound_reasoning_effort_is_accepted(model_id: str) -> None:
    llm = _llm(model_id, reasoning_effort="low").bind(reasoning_effort="minimal")
    result = llm.invoke([HumanMessage(content="Reply with the single word: ready")])
    assert isinstance(result, AIMessage)
    assert isinstance(result.content, str) and result.content.strip()


@pytest.mark.requires("oci")
@pytest.mark.parametrize("model_id", _OPENAI)
async def test_async_reasoning_effort_is_accepted(model_id: str) -> None:
    result = await _llm(model_id, reasoning_effort="low").ainvoke(
        [HumanMessage(content="Reply with the single word: ready")]
    )
    assert isinstance(result, AIMessage)
    assert isinstance(result.content, str) and result.content.strip()
