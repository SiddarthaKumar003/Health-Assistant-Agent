from functools import lru_cache
from typing import Type

from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.utils.function_calling import convert_to_openai_function
from langchain_groq import ChatGroq
from pydantic import BaseModel

load_dotenv()


@lru_cache(maxsize=None)
def structured_llm(schema: Type[BaseModel]):
    """
    A Groq-hosted model whose reply must match `schema`.

    langchain-groq's with_structured_output() drops the `strict` flag, and
    without it the model sometimes returns the wrong JSON shape. So the
    strict response format is set here directly.
    """
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
        reasoning_effort="low",
        timeout=60,
        max_retries=3,  # waits as long as Groq asks when rate limited
    )
    function = convert_to_openai_function(schema, strict=True)
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": schema.__name__,
            "strict": True,
            "schema": function["parameters"],
        },
    }
    return llm.bind(response_format=response_format) | PydanticOutputParser(
        pydantic_object=schema
    )
