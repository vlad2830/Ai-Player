"""Allow running the package as `python -m app`, delegating to app.main."""

from app.main import main

raise SystemExit(main())
