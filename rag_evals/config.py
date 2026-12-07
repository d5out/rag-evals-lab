"""Configuration loading for experiment YAML files, environment variables, and pricing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class EnvSettings(BaseSettings):
    """Environment-backed secrets and service endpoints."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    anthropic_api_key: str = ""
    openai_api_key: str = ""
    ollama_host: str = "http://localhost:11434"
    elasticsearch_url: str = "http://localhost:9200"


class ChunkingConfig(BaseModel):
    strategy: Literal["fixed", "heading"] = "fixed"
    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap: int = Field(default=100, ge=0)


class EmbeddingConfig(BaseModel):
    provider: Literal["local", "hash"] = "local"
    model: str = "BAAI/bge-small-en-v1.5"


class RetrievalConfig(BaseModel):
    backend: Literal["memory", "elastic"] = "memory"
    mode: Literal["dense", "bm25", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    es_index: str = "rag_evals_chunks"


class GeneratorConfig(BaseModel):
    provider: Literal["anthropic", "openai", "ollama", "mock"] = "anthropic"
    model: str = "claude-sonnet-4-20250514"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, gt=0)
    prompt_template: str = "answer_v1.md"


class JudgeConfig(BaseModel):
    provider: Literal["anthropic", "openai", "ollama", "mock"] = "openai"
    model: str = "gpt-4o-mini"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, gt=0)


class RunConfig(BaseModel):
    run_name: str
    description: str = ""
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    generator: GeneratorConfig = Field(default_factory=GeneratorConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)

    def config_hash(self) -> str:
        """Return a short deterministic SHA-256 hash of the configuration."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


class ModelPrice(BaseModel):
    input_per_1m: float = 0.0
    output_per_1m: float = 0.0


class PricesConfig(BaseModel):
    checked_date: str = ""
    models: dict[str, dict[str, ModelPrice]] = Field(default_factory=dict)

    def estimate_cost(
        self, provider: str, model: str, input_tokens: int, output_tokens: int
    ) -> float:
        """Estimate USD cost for a single completion."""
        provider_prices = self.models.get(provider, {})
        price = provider_prices.get(model)
        if price is None:
            return 0.0
        return (input_tokens * price.input_per_1m + output_tokens * price.output_per_1m) / 1_000_000


class GateThresholds(BaseModel):
    correctness_pct: float = 3.0
    faithfulness: float = 0.03
    refusal_accuracy_pct: float = 5.0


class GateConfig(BaseModel):
    max_drop: GateThresholds = Field(default_factory=GateThresholds)


def load_env(env_path: Path | None = None) -> EnvSettings:
    """Load .env if present and return EnvSettings."""
    if env_path is not None:
        load_dotenv(env_path, override=False)
    else:
        load_dotenv(override=False)
    return EnvSettings()


def load_run_config(path: Path) -> RunConfig:
    """Load a RunConfig from a YAML file."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return RunConfig.model_validate(data)


def load_prices(path: Path = Path("configs/prices.yaml")) -> PricesConfig:
    """Load model token prices from YAML."""
    if not path.exists():
        return PricesConfig()
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return PricesConfig.model_validate(data)


def load_gate_config(path: Path = Path("configs/gate.yaml")) -> GateConfig:
    """Load regression gate thresholds from YAML."""
    if not path.exists():
        return GateConfig()
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return GateConfig.model_validate(data)
