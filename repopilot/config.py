from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, read from environment variables or a .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://repopilot:repopilot@localhost:5432/repopilot"
    groq_api_key: str = ""
    llm_model: str = "llama-3.3-70b-versatile"
    # embed_dim must match the embedding model's output size (bge-small = 384).
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_dim: int = 384
    top_k: int = 8
    search_mode: Literal["hybrid", "vector", "keyword"] = "hybrid"
    rerank: bool = False
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    # A different model family from llm_model, so the judge is not grading its own answers.
    judge_model: str = "openai/gpt-oss-120b"
    agent_max_tool_rounds: int = 6
    # Optional: raises GitHub's unauthenticated limit of 60 issue requests per hour.
    github_token: str = ""
    # Folder with model.onnx + tokenizer.json from `python -m repopilot.classifier export`.
    classifier_dir: str = ""
    # LLM list prices in USD per million tokens, for cost tracking. Defaults: Groq's price for
    # llama-3.3-70b-versatile when this was written; check the provider's current pricing.
    llm_input_usd_per_mtok: float = 0.59
    llm_output_usd_per_mtok: float = 0.79
    # Auth for the public demo. Empty ADMIN_TOKEN = local dev mode, everything open.
    admin_token: str = ""
    require_auth: bool = False  # set in production: refuse to start without ADMIN_TOKEN
    cookie_secure: bool = False  # set in production (HTTPS only)
    session_hours: int = 12
    trust_proxy: bool = False  # set behind an ingress that appends X-Forwarded-For
    # Public (non-admin) limits on the LLM-backed endpoints.
    public_requests_per_hour: int = 30
    daily_budget_usd: float = 1.0
    # Built React UI (`npm run build` in web/); served at / when it exists.
    web_dir: str = "web/dist"
    max_file_bytes: int = 200_000
    max_repo_files: int = 5_000
