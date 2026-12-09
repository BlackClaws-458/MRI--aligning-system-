from __future__ import annotations

import json
from dataclasses import asdict

from app.config import Settings
from app.services import ApplicationServices


def main() -> None:
    services = ApplicationServices(Settings.from_environment())
    services.initialize()
    print(json.dumps(asdict(services.atlas_state), indent=2))
    if not services.atlas_state.loaded:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
