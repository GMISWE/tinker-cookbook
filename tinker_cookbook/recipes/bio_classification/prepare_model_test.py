"""The head-preparation CLI accepts either a checkpoint directory or an HF base."""

import json
from pathlib import Path
from unittest.mock import Mock

import chz
import huggingface_hub
import pytest

from tinker_cookbook.recipes.bio_classification import prepare_model


def test_checkpoint_cli_does_not_require_an_hf_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    download = Mock(side_effect=AssertionError("checkpoint preparation must not download"))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)

    chz.nested_entrypoint(
        prepare_model.main,
        argv=[f"checkpoint_dir={tmp_path}", "head=sequence", "labels=none,acceptor,donor"],
    )

    config = json.loads((tmp_path / "config.json").read_text())
    assert config == {
        "model_type": "evo2",
        "architectures": ["Evo2ForSequenceClassification"],
        "num_labels": 3,
        "id2label": {"0": "none", "1": "acceptor", "2": "donor"},
        "label2id": {"none": 0, "acceptor": 1, "donor": 2},
    }
    assert capsys.readouterr().out.strip() == str(tmp_path)
    download.assert_not_called()


@pytest.mark.parametrize("explicit_out", [False, True])
def test_hf_cli_still_prepares_the_requested_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit_out: bool
) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text(
        json.dumps({"model_type": "esm", "architectures": ["EsmForMaskedLM"]})
    )
    (snapshot / "model.safetensors").write_bytes(b"local fixture")
    download = Mock(return_value=str(snapshot))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    out = tmp_path / "head" if explicit_out else prepare_model.default_out("local/esm", "token", 3)
    argv = ["base=local/esm", "head=token", "labels=C,E,H"]
    if explicit_out:
        argv.append(f"out={out}")

    chz.nested_entrypoint(prepare_model.main, argv=argv)

    download.assert_called_once_with("local/esm")
    config = json.loads((out / "config.json").read_text())
    assert config["architectures"] == ["EsmForTokenClassification"]
    assert config["id2label"] == {"0": "C", "1": "E", "2": "H"}
    assert (out / "model.safetensors").resolve() == snapshot / "model.safetensors"


@pytest.mark.parametrize("argv", [[], ["base="]])
def test_cli_requires_a_source_before_downloading(
    monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> None:
    download = Mock(side_effect=AssertionError("a missing base must not download"))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)

    with pytest.raises(ValueError, match="base is required when checkpoint_dir is not set"):
        chz.nested_entrypoint(prepare_model.main, argv=argv)

    download.assert_not_called()
