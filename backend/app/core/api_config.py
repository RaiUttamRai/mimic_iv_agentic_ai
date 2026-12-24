from dataclasses import dataclass


@dataclass(frozen=True)
class APISettings:
    name: str = "ICU Insights Research API"
    service: str = "icu-insights-api"
    version: str = "1.0.0"
    api_prefix: str = "/api/v1"
    phase: str = "11.1"
    environment: str = "local-development"
    allowed_origins: tuple[str, ...] = (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    )


settings = APISettings()
