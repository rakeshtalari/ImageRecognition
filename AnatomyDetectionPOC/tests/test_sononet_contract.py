from models.classifiers.sononet import SONONET_DESCRIPTORS, SONONET_LABELS


def test_sononet_has_exact_upstream_class_vocabulary() -> None:
    assert len(SONONET_LABELS) == 14
    assert SONONET_LABELS[0] == "3VV"
    assert SONONET_LABELS[-1] == "Spine (sag.)"
    assert set(SONONET_LABELS) == set(SONONET_DESCRIPTORS)


def test_background_is_intentionally_not_reported_as_anatomy() -> None:
    background = SONONET_DESCRIPTORS["Background"]
    assert not background.supported
    assert background.anatomy is None
    assert background.standard_plane is None
