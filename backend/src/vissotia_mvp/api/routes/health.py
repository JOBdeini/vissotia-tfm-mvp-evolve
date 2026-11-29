from fastapi import APIRouter

from vissotia_mvp import __version__

router = APIRouter(tags=["system"])


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "vissotia-tfm-mvp", "version": __version__}
