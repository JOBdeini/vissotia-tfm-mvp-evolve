from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from vissotia_mvp.api.routes.assistant import router as assistant_router
from vissotia_mvp.api.routes.health import router as health_router
from vissotia_mvp.api.routes.valuations import router as valuations_router
from vissotia_mvp.core.settings import get_settings

settings = get_settings()

app = FastAPI(
    title="VISSOTIA TFM MVP API",
    version="0.1.0",
    description="API del valorador público básico y del asistente Qué es VISSOTIA.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
app.include_router(health_router)
app.include_router(valuations_router, prefix="/api/v1")
app.include_router(assistant_router, prefix="/api/v1")
