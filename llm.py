"""Thin adapter around the language models of the pipeline.

Only this module knows provider APIs, so the rest of the pipeline is independent of the
models it uses. Three providers are supported:

  gemini   Google Gemini through LangChain (GenerateContent API).
  anthropic Claude through LangChain (Anthropic Messages API).
  openai   Any endpoint that speaks the OpenAI chat completions format. Besides OpenAI
           this covers local servers such as Ollama or LM Studio and most hosted
           gateways, so a local model needs no code change.

Each call is made in a role. The role "answer" writes the answers; the role "verify"
decomposes and checks them. Each role is configured by five settings, taken from the
environment with priority and otherwise from config.py:

  role answer:  LLM_PROVIDER     LLM_MODEL     LLM_URL     LLM_API_KEY     LLM_REASONING
  role verify:  VERIFY_PROVIDER  VERIFY_MODEL  VERIFY_URL  VERIFY_API_KEY  VERIFY_REASONING

REASONING sets how much a reasoning model thinks before it answers, e.g. "none", "low" or
"high"; unset leaves the provider default. Thinking dominates the response time of local
reasoning models, and models without reasoning reject the setting, so it is opt-in.

A verify setting that is not set falls back to the answer setting of the same name. The
model, endpoint, key and reasoning fall back only while both roles use the same provider, so the key
of one provider is never sent to another. Example of a local model:

  LLM_PROVIDER=openai LLM_URL=http://localhost:11434/v1/chat/completions LLM_MODEL=<name>
"""
import json
import os
import re

import config


class LLMError(RuntimeError):
    """The model could not be reached or returned no usable answer."""


class FormatError(LLMError):
    """The model answered, but not in the requested form."""


# provider -> (default API URL, default model, key required)
PROVIDERS = {
    "gemini": ("https://generativelanguage.googleapis.com",
               "gemini-3.8-flash", True),
    "openai": ("https://api.openai.com/v1/chat/completions", None, False),
    "anthropic": ("https://api.anthropic.com", None, True),
}

# role -> prefix of its settings; the first role is the one every other role falls back to
ROLES = {"answer": "LLM", "verify": "VERIFY"}


def setting(name):
    return os.environ.get(name) or getattr(config, name, None)


def resolve(role):
    """-> (provider, model, url, key, reasoning) of a role, fallbacks and defaults applied."""
    if role not in ROLES:
        raise LLMError(f"unknown role {role!r} (supported: {', '.join(ROLES)})")
    base, own = "LLM", ROLES[role]
    provider = setting(f"{own}_PROVIDER") or setting(f"{base}_PROVIDER")
    if provider not in PROVIDERS:
        raise LLMError(f"unknown {own}_PROVIDER {provider!r} "
                       f"(supported: {', '.join(PROVIDERS)})")
    inherit = own != base and provider == setting(f"{base}_PROVIDER")

    def value(name):
        return setting(f"{own}_{name}") or (setting(f"{base}_{name}") if inherit else None)

    default_url, default_model, needs_key = PROVIDERS[provider]
    model, url, key = value("MODEL") or default_model, value("URL") or default_url, \
        value("API_KEY")
    if not model:
        raise LLMError(f"{own}_MODEL is not set; provider {provider} has no default model")
    if needs_key and not key:
        raise LLMError(f"{own}_API_KEY is not set; provider {provider} requires a key")
    return provider, model, url, key, value("REASONING")


def _chat(settings, temperature, as_json, timeout):
    """Build a LangChain chat model using only this role's resolved settings."""
    provider, model, url, key, reasoning = settings
    base_url = url.rstrip("/")
    options = {"model": model, "timeout": timeout}

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        # The SDK appends /chat/completions to its base URL.
        if base_url.endswith("/chat/completions"):
            base_url = base_url[:-len("/chat/completions")]
        options.update(base_url=base_url, api_key=key or "local",
                       temperature=temperature, max_retries=0,
                       use_responses_api=False)
        if reasoning is not None:
            options["reasoning_effort"] = reasoning
        chat = ChatOpenAI(**options)
        if as_json:
            chat = chat.bind(response_format={"type": "json_object"})
        return chat

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        # The SDK appends /v1/messages to its base URL.
        if base_url.endswith("/v1/messages"):
            base_url = base_url[:-len("/v1/messages")]
        options.update(base_url=base_url, api_key=key, max_tokens=8192,
                       max_retries=0)
        if reasoning == "none":
            options["thinking"] = {"type": "disabled"}
        elif reasoning is not None:
            # Adaptive thinking/effort is opt-in and requires a compatible model.
            options["reasoning_effort"] = reasoning
        # New Claude models reject temperature, even without explicit thinking.
        # Always leave it at the provider default, including JSON verification.
        # JSON is instruction-based; generate_json adds the instruction and parses it.
        return ChatAnthropic(**options)

    from langchain_google_genai import ChatGoogleGenerativeAI

    # Accept legacy Interactions URLs; the SDK now builds GenerateContent URLs.
    if base_url.endswith("/v1beta/interactions"):
        base_url = base_url[:-len("/v1beta/interactions")]
    # Google counts the initial attempt: 1 disables retries, whereas 0 does not.
    options.update(base_url=base_url, google_api_key=key,
                   vertexai=False, max_retries=1)
    if reasoning is not None:
        options["thinking_level"] = reasoning
    chat = ChatGoogleGenerativeAI(**options)
    # Bind at call time so None leaves the provider's temperature default intact.
    # Gemini JSON remains instruction-based, as in the original connector.
    return chat.bind(temperature=temperature)


def _error(settings, error):
    provider, model, url, _, _ = settings
    if isinstance(error, ImportError):
        return LLMError("LangChain provider integration is missing; run uv sync")
    return LLMError(f"{provider} {model} at {url}: {str(error)[:300]}")


def generate(system, prompt, role="answer", temperature=None, timeout=120, as_json=False):
    """Return answer text through LangChain; None leaves temperature at provider default.

    Anthropic always uses its default temperature. as_json requests OpenAI JSON mode.
    Use generate_json to also instruct and parse.
    """
    settings = resolve(role)
    try:
        chat = _chat(settings, temperature, as_json, timeout)
        response = chat.invoke([("system", system), ("human", prompt)])
        text = response.text.strip()
    except Exception as e:
        raise _error(settings, e) from None
    if not text:
        raise LLMError(f"{settings[0]} {settings[1]}: response contains no text")
    return text


def stream(system, prompt, role="answer", temperature=None, timeout=120):
    """Yield answer text as LangChain streams it, for any provider."""
    settings = resolve(role)
    produced = False
    try:
        chat = _chat(settings, temperature, False, timeout)
        for chunk in chat.stream([("system", system), ("human", prompt)]):
            piece = chunk.text
            if piece:
                produced = True
                yield piece
    except Exception as e:
        raise _error(settings, e) from None
    if not produced:
        raise LLMError(f"{settings[0]} {settings[1]}: response contains no text")


JSON_NOTE = "Antworte ausschließlich mit gültigem JSON, ohne weiteren Text."
FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


def parse_json(text):
    """-> the JSON value in a model response; tolerates a surrounding code fence."""
    match = FENCE.match(text.strip())
    try:
        return json.loads(match.group(1) if match else text)
    except ValueError:
        raise FormatError(f"response is not valid JSON: {text[:200]!r}") from None


def generate_json(system, prompt, role="verify", temperature=0, timeout=600):
    """-> the model's answer parsed as JSON. Requests temperature 0 where supported.

    The instruction to answer in JSON is appended to the system instruction, because not
    every provider offers a JSON mode and some require the instruction even with one.
    """
    return parse_json(generate(f"{system}\n\n{JSON_NOTE}", prompt, role, temperature,
                               timeout, as_json=True))
