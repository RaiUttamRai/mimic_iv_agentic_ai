from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from app.api.v1.router import api_router
from app.core.api_config import settings


def create_app() -> FastAPI:

    application = FastAPI(
        title=settings.name,
        version=settings.version,
        description="MIMIC-IV Agentic AI Research API",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json"
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.allowed_origins),
        allow_credentials=False,
        allow_methods=["GET"],
        allow_headers=["Accept", "Content-Type"]
    )

    application.include_router(
        api_router,
        prefix=settings.api_prefix
    )

    @application.get("/", include_in_schema=False)
    def root():
        return RedirectResponse(
            url="/docs",
            status_code=307
        )

    return application


app = create_app()