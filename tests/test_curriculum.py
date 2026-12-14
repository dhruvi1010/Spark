from scripts.validate_curriculum import load, validate


def test_curriculum_valid():
    assert validate(load()) == []
