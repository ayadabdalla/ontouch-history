import pytest

from config.registry import ComponentRegistry


class _A:
    def __init__(self, x=0):
        self.x = x


class _B:
    pass


class TestComponentRegistryRegister:
    def test_register_and_get(self):
        r = ComponentRegistry()
        r.register("a", _A)
        assert r.get("a") is _A

    def test_duplicate_key_raises(self):
        r = ComponentRegistry()
        r.register("a", _A)
        with pytest.raises(KeyError, match="already registered"):
            r.register("a", _B)

    def test_unknown_key_raises(self):
        r = ComponentRegistry()
        with pytest.raises(KeyError, match="Unknown component"):
            r.get("missing")

    def test_contains_registered_key(self):
        r = ComponentRegistry()
        r.register("a", _A)
        assert "a" in r

    def test_does_not_contain_unregistered_key(self):
        r = ComponentRegistry()
        assert "a" not in r

    def test_keys_returns_registered(self):
        r = ComponentRegistry()
        r.register("x", _A)
        r.register("y", _B)
        assert set(r.keys()) == {"x", "y"}


class TestComponentRegistryBuild:
    def test_build_instantiates_class(self):
        r = ComponentRegistry()
        r.register("a", _A)
        instance = r.build("a")
        assert isinstance(instance, _A)

    def test_build_passes_kwargs(self):
        r = ComponentRegistry()
        r.register("a", _A)
        instance = r.build("a", x=99)
        assert instance.x == 99

    def test_build_unknown_key_raises(self):
        with pytest.raises(KeyError):
            ComponentRegistry().build("missing")


class TestComponentRegistryDecorator:
    def test_add_decorator_registers_class(self):
        r = ComponentRegistry()

        @r.add("my_class")
        class _C:
            pass

        assert r.get("my_class") is _C

    def test_add_decorator_returns_class_unchanged(self):
        r = ComponentRegistry()

        @r.add("c")
        class _C:
            val = 42

        assert _C.val == 42


class TestGlobalRegistry:
    """The global registry in config.registry should populate at import time."""

    def test_global_registry_has_expected_keys(self):
        from config.registry import registry
        # These use only stdlib deps — always available
        expected = {
            "prep.bg_sub",
            "prep.normalize",
            "prep.deformation",
            "prep.force_cal",
            "prep.field_norm",
        }
        for key in expected:
            assert key in registry, f"Expected '{key}' in global registry"

    def test_global_registry_build_bg_sub(self):
        from config.registry import registry
        from touch.preprocessing.optical.background import BackgroundSubtraction
        instance = registry.build("prep.bg_sub")
        assert isinstance(instance, BackgroundSubtraction)
