from services.measurement_service import MeasurementRecommendationService


def test_known_abdomen_plane_has_ac_recommendation() -> None:
    service = MeasurementRecommendationService()
    assert service.recommend("Fetal Abdomen", "Standard abdominal plane") == [
        "AC — abdominal circumference"
    ]


def test_unknown_or_unpaired_anatomy_does_not_make_a_recommendation() -> None:
    service = MeasurementRecommendationService()
    assert service.recommend("Fetal Heart", "Four-chamber view") == []
    assert service.recommend(None, "Four-chamber view") == []
