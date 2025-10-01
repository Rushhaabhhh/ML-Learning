"""Smoke test for the importable, dependency-free package."""

import ml_masterclass


def test_package_exposes_a_version():
    assert ml_masterclass.__version__
