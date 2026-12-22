"""models/registry.json: the single list of deployable models. The Flask app (Phase 8) reads only this."""
import json

import config as C

REGISTRY_PATH = C.MODELS_DIR / "registry.json"


def load_registry() -> dict:
    if REGISTRY_PATH.exists():
        with open(REGISTRY_PATH) as f:
            return json.load(f)
    return {"models": []}


def upsert_many(entries: list) -> None:
    """Insert or replace entries keyed by entry['id']."""
    reg = load_registry()
    by_id = {m["id"]: m for m in reg["models"]}
    for e in entries:
        by_id[e["id"]] = e
    reg["models"] = sorted(by_id.values(), key=lambda m: m["id"])
    C.MODELS_DIR.mkdir(exist_ok=True)
    with open(REGISTRY_PATH, "w") as f:
        json.dump(reg, f, indent=2)
