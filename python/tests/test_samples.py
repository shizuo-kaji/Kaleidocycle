"""Tests for the shared notebook/web sample catalogue."""

from __future__ import annotations

import json
from pathlib import Path

from kaleidocycle.geometry import Kaleidocycle
from kaleidocycle.samples import (
    build_web_sample_fallback,
    export_sample,
    load_sample,
    sample_catalogue,
    sample_shape_score,
    select_presentable_generic,
)


def test_repository_catalogue_is_named_and_loadable() -> None:
    catalogue = sample_catalogue()

    assert catalogue["default"] == "principal_k9_minimum"
    default = load_sample(catalogue["default"])
    assert default.n == 9 and default.sign == -1
    names = {entry["name"] for entry in catalogue["samples"]}
    assert {
        "generic_k8_nonoriented",
        "generic_k9_oriented",
        "generic_k15_noncritical",
    } <= names
    for name in names:
        assert load_sample(name).name == name


def test_export_sample_builds_catalogue_and_fallback(tmp_path: Path) -> None:
    comment = r"反向きの閉鎖条件は $B_{n+N}=-B_n$。"
    cycle = Kaleidocycle.random(
        8,
        sign=-1,
        seed=0,
        name="generic_k8_test",
        comment=comment,
        metadata={"kind": "generic", "non_critical": True},
    )

    output = export_sample(cycle, directory=tmp_path, default=True)

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["name"] == "generic_k8_test"
    assert payload["metadata"]["web_default"] is True
    assert payload["metadata"]["oriented"] is False
    sample = load_sample("generic_k8_test", tmp_path)
    assert sample.name == "generic_k8_test" and sample.sign == -1
    assert sample.comment == payload["comment"] == comment
    assert sample.metadata["kind"] == "generic"

    catalogue = sample_catalogue(tmp_path)
    assert catalogue["default"] == "generic_k8_test"
    assert catalogue["samples"][0]["file"] == "generic_k8_test.json"

    fallback = build_web_sample_fallback(
        tmp_path / "sample-fallback.js", directory=tmp_path
    )
    text = fallback.read_text(encoding="utf-8")
    assert "window.KALEIDOCYCLE_SAMPLE_FALLBACK" in text
    assert '"generic_k8_test"' in text


def test_shape_selection_records_reproducible_quality() -> None:
    cycle = select_presentable_generic(8, sign=-1, seeds=range(3))

    assert cycle.sign == -1
    assert cycle.metadata["created_from"] == "presentable_generic_search"
    assert cycle.metadata["seed"] in range(3)
    assert cycle.metadata["shape_quality"] == sample_shape_score(cycle)
