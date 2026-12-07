"""Deterministic, configuration-backed measurement *recommendations* only."""

from __future__ import annotations

import json
from pathlib import Path


class MeasurementRecommendationService:
    """Map a supported anatomy/plane pair to possible measurements.

    This service deliberately does not produce values, contours, calipers or
    clinical suitability claims.  Those require calibration and validated
    segmentation/landmark models in later phases.
    """

    def __init__(self, mapping_path: Path | None = None) -> None:
        project_root = Path(__file__).resolve().parents[1]
        self.mapping_path = mapping_path or project_root / "config" / "measurement_mapping.json"
        with self.mapping_path.open(encoding="utf-8") as mapping_file:
            self._mapping: dict[str, dict[str, list[str]]] = json.load(mapping_file)

    def recommend(self, anatomy: str | None, standard_plane: str | None) -> list[str]:
        if not anatomy or not standard_plane:
            return []
        return list(self._mapping.get(anatomy, {}).get(standard_plane, []))
