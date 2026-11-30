from __future__ import annotations

import uvicorn

from llm_server.config import settings
from llm_server.server import create_app

if __name__ == "__main__":
    app = create_app()
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
        reload=False,
        http="h11",
        proxy_headers=False,
    )
