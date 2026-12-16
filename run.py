"""Quick runner for the Agent Orchestration System."""

from __future__ import annotations

import sys

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "ui":
        import streamlit.web.cli as stcli

        sys.argv = ["streamlit", "run", "src/ui/streamlit_app.py"]
        sys.exit(stcli.main())
    elif len(sys.argv) > 1 and sys.argv[1] == "api":
        import uvicorn

        uvicorn.run("src.api.app:app", host="0.0.0.0", port=8000, reload=True)
    elif len(sys.argv) > 1 and sys.argv[1] == "worker":
        from src.queue.celery_app import celery_app

        celery_app.worker_main(["worker", "--loglevel=info"])
    else:
        print("Usage:")
        print("  python run.py ui    - Start Streamlit dashboard")
        print("  python run.py api   - Start FastAPI server")
        print("  python run.py worker - Start Celery worker")