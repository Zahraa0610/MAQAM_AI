"""Run from repository root: python -m uvicorn app.backend.main:app --reload."""

from fastapi import FastAPI, HTTPException

from .schemas import HealthResponse, StudioStatus, UnavailableDetail
from .service import InferenceService, InferenceUnavailable


def create_app(service: InferenceService | None = None) -> FastAPI:
    adapter = service if service is not None else InferenceService()
    api = FastAPI(title='MAQAM Studio API', version='0.1.0',
                  description='Local Phase 1 foundation. Inference is not enabled.')

    @api.get('/api/health', response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse()

    @api.get('/api/studio/status', response_model=StudioStatus)
    def studio_status() -> StudioStatus:
        return adapter.status()

    @api.post('/api/continuations', status_code=503,
              responses={503: {'description': 'Inference is not enabled in Phase 1.'}})
    def continuations() -> None:
        try:
            adapter.generate()
        except InferenceUnavailable as error:
            detail = UnavailableDetail(message=str(error))
            raise HTTPException(status_code=503, detail=detail.model_dump()) from error

    return api


app = create_app()
