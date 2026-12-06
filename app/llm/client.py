from __future__ import annotations

from dataclasses import dataclass, field

class ProviderRequestBudgetExceeded(RuntimeError):
    pass


@dataclass
class ProviderRequestBudget:
    """A shared counter for actual provider calls made for stable slot IDs."""
    max_requests_per_slot: int
    counts: dict[str, int] = field(default_factory=dict)

    def consume(self, slot_ids: list[str] | None) -> None:
        ids = [str(value) for value in (slot_ids or ["__request__"])]
        exhausted = [sid for sid in ids if self.counts.get(sid, 0) >= self.max_requests_per_slot]
        if exhausted:
            raise ProviderRequestBudgetExceeded(
                "provider request budget exhausted for " + ", ".join(exhausted)
            )
        for sid in ids:
            self.counts[sid] = self.counts.get(sid, 0) + 1

    def remaining(self, slot_id: str) -> int:
        return max(0, self.max_requests_per_slot - self.counts.get(str(slot_id), 0))


def request_structured(
    client: object,
    prompt: str,
    *,
    json_schema: dict | None = None,
    response_model: type | None = None,
    schema_name: str,
    agent: str = "generator",
    item_count: int = 1,
    operation: str = "default",
    expected_ids: list[str] | None = None,
    expected_id_field: str | None = None,
    local_json: bool = False,
    system_prompt: str | None = None,
    temperature: float = 0.1,
    max_tokens: int = 4096,
    timeout: float | None = None,
    request_budget: ProviderRequestBudget | None = None,
) -> object:
    """Use provider structured output with the shared provider scheduler."""
    from app import config
    from app.deadlines import clamp_timeout
    from app.llm.scheduler import llm_request_slot

    with llm_request_slot(
        agent=agent, operation=operation,
        provider=str(getattr(client, "provider_name", "")),
    ):
        return _request_structured_unlimited(
            client, prompt, json_schema=json_schema, response_model=response_model,
            schema_name=schema_name, agent=agent, item_count=item_count,
            operation=operation, expected_ids=expected_ids,
            expected_id_field=expected_id_field, local_json=local_json,
            system_prompt=system_prompt, temperature=temperature,
            max_tokens=max_tokens, timeout=clamp_timeout(min(
                config.LLM_REQUEST_TIMEOUT_SECONDS,
                config.LLM_REQUEST_TIMEOUT_SECONDS if timeout is None else timeout,
            )), request_budget=request_budget,
        )


def _request_structured_unlimited(
    client: object,
    prompt: str,
    *,
    json_schema: dict | None = None,
    response_model: type | None = None,
    schema_name: str,
    agent: str = "generator",
    item_count: int = 1,
    operation: str = "default",
    expected_ids: list[str] | None = None,
    expected_id_field: str | None = None,
    local_json: bool = False,
    system_prompt: str | None = None,
    temperature: float = 0.1,
    max_tokens: int = 4096,
    timeout: float = 350,
    request_budget: ProviderRequestBudget | None = None,
) -> object:
    from app.llm.math_strings import MATH_JSON_CONTRACT, sanitize_math_strings

    if agent == "generator":
        system_prompt = "\n\n".join(filter(None, [system_prompt, MATH_JSON_CONTRACT]))
    if json_schema is None:
        if response_model is None:
            raise ValueError("response_model or json_schema is required")
        from app.llm.schemas import strict_json_schema

        json_schema = strict_json_schema(response_model)
    method = getattr(client, "chat_structured", None)
    if callable(method) and getattr(
        client, "supports_agent_structured_output", False
    ):
        if response_model is None:
            raise ValueError("DeepSeek structured output requires a Pydantic model")
        result = method(
            prompt,
            response_model=response_model,
            json_schema=json_schema,
            schema_name=schema_name,
            agent=agent,
            item_count=item_count,
            operation=operation,
            expected_ids=expected_ids,
            expected_id_field=expected_id_field,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            request_budget=request_budget,
        )
        return sanitize_math_strings(result)
    if request_budget is not None:
        request_budget.consume(expected_ids)
    if local_json:
        return sanitize_math_strings(client.chat_json(
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        ))
    if callable(method):
        return sanitize_math_strings(method(
            prompt,
            json_schema=json_schema,
            schema_name=schema_name,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        ))
    return sanitize_math_strings(client.chat_json(
        prompt,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
    ))
