"""Run from repository root: python -m uvicorn app.backend.main:app --reload.

Hosted mode: if MAQAM_STATIC_DIR points at the built frontend (app/frontend/dist), the same server also serves the
website, so one URL works for the studio and its /api routes (see deploy/README.md).
"""

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .schemas import (ContinuationRequest, ContinuationResponse, ErrorDetail, HealthResponse, StudioStatus, TonicAnalysis,
                      TonicRequest, UnavailableDetail)
from .service import InferenceService, InferenceUnavailable, RequestRejected


def create_app(service: InferenceService | None = None) -> FastAPI:
    adapter = service if service is not None else InferenceService()
    api = FastAPI(title='MAQAM Studio API', version='0.2.0',
                  description='Local MAQAM AI studio: MIDI upload, maqam-conditioned continuation and MIDI export.')

    def unavailable(error):
        return HTTPException(status_code=503, detail=UnavailableDetail(message=str(error)).model_dump())

    @api.get('/api/health', response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse()

    @api.get('/api/studio/status', response_model=StudioStatus)
    def studio_status() -> StudioStatus:
        return adapter.status()

    @api.get('/api/studio/options', responses={503: {'description': 'Generation engine unavailable.'}})
    def studio_options() -> dict:
        try:
            return adapter.options()
        except InferenceUnavailable as error:
            raise unavailable(error) from error

    @api.post('/api/tonic', response_model=TonicAnalysis,
              responses={422: {'description': 'The MIDI file was rejected.'},
                         503: {'description': 'Generation engine unavailable.'}})
    def tonic(request: TonicRequest) -> dict:
        try:
            return adapter.analyze_tonic(request)
        except RequestRejected as error:
            raise HTTPException(status_code=422, detail=ErrorDetail(code=error.code, message=str(error)).model_dump()) from error
        except InferenceUnavailable as error:
            raise unavailable(error) from error

    @api.post('/api/continuations', response_model=ContinuationResponse,
              responses={422: {'description': 'The MIDI file or settings were rejected.'},
                         503: {'description': 'Generation engine unavailable.'}})
    def continuations(request: ContinuationRequest) -> dict:
        try:
            return adapter.generate(request)
        except RequestRejected as error:
            raise HTTPException(status_code=422, detail=ErrorDetail(code=error.code, message=str(error)).model_dump()) from error
        except InferenceUnavailable as error:
            raise unavailable(error) from error

    static = os.environ.get('MAQAM_STATIC_DIR')
    if static and (Path(static) / 'index.html').exists():
        root = Path(static).resolve()
        api.mount('/assets', StaticFiles(directory=root / 'assets'), name='assets')

        @api.get('/{path:path}', include_in_schema=False)
        def frontend(path: str):
            if path.startswith('api/'):
                raise HTTPException(status_code=404)
            target = (root / path).resolve()
            if path and target.is_file() and root in target.parents:
                return FileResponse(target)
            return FileResponse(root / 'index.html')   # hash routes (#/studio) are handled by the page itself

    return api


app = create_app()
