from __future__ import annotations

import uvicorn

from downloader.config import settings
from downloader.server import create_app

if __name__ == "__main__":
    app = create_app()
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
        reload=False,
        http="h11",
    )
