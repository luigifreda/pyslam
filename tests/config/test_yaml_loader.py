"""
* This file is part of PYSLAM
*
* Copyright (C) 2016-present Luigi Freda <luigi dot freda at gmail dot com>
*
* PYSLAM is free software: you can redistribute it and/or modify
* it under the terms of the GNU General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* PYSLAM is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License
* along with PYSLAM. If not, see <http://www.gnu.org/licenses/>.
"""

"""Tests for pyslam.utilities.yaml_loader: YAML 1.1 reads `3e-6` as a string; this loader reads it as a float."""

import math
from pathlib import Path

import pytest
import yaml

from pyslam.utilities.yaml_loader import FullLoader, SafeLoader, load_yaml, safe_load_yaml

ROOT = Path(__file__).resolve().parents[2]
LOADERS = [load_yaml, safe_load_yaml]


@pytest.mark.parametrize("load", LOADERS)
@pytest.mark.parametrize(
    "text, expected",
    [
        ("3e-6", 3e-6),
        ("3E-6", 3e-6),
        ("1e5", 1e5),
        ("-2e3", -2e3),
        ("+4e+2", 4e2),
        ("1_000e2", 1e5),
        # Already floats in YAML 1.1; must stay so.
        ("3.0e-6", 3e-6),
        ("1.5", 1.5),
        ("-0.25", -0.25),
        (".5", 0.5),
        ("1.", 1.0),
    ],
)
def test_floats(load, text, expected):
    value = load(f"a: {text}")["a"]
    assert isinstance(value, float)
    assert value == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("load", LOADERS)
def test_special_floats(load):
    data = load("a: .inf\nb: -.inf\nc: .nan")
    assert data["a"] == math.inf and data["b"] == -math.inf and math.isnan(data["c"])


@pytest.mark.parametrize("load", LOADERS)
@pytest.mark.parametrize("text, expected", [("10", 10), ("-3", -3), ("0", 0), ("0x1F", 31), ("1_000", 1000)])
def test_integers_stay_integers(load, text, expected):
    value = load(f"a: {text}")["a"]
    assert isinstance(value, int) and not isinstance(value, bool)
    assert value == expected


@pytest.mark.parametrize("load", LOADERS)
@pytest.mark.parametrize(
    "text, expected",
    [
        ("'3e-6'", "3e-6"),  # quoted: the author asked for a string
        ('"1e5"', "1e5"),
        ("'06'", "06"),  # KITTI sequence names
        ("3e-6px", "3e-6px"),
        ("e5", "e5"),
        ("1e", "1e"),
        ("1e5.0", "1e5.0"),
        ("1.2.3", "1.2.3"),
        ("video.mp4", "video.mp4"),
        ("grid_fast", "grid_fast"),
    ],
)
def test_strings_stay_strings(load, text, expected):
    assert load(f"a: {text}")["a"] == expected


@pytest.mark.parametrize("load", LOADERS)
def test_booleans_and_nested_values(load):
    data = load("flag: true\ndisabled: false\nnested:\n  sigma2: 1e-4\n  list: [1e-3, 2, '3e-1', x]\n")
    assert data["flag"] is True and data["disabled"] is False
    assert data["nested"]["sigma2"] == pytest.approx(1e-4)
    assert data["nested"]["list"][0] == pytest.approx(1e-3)
    assert data["nested"]["list"][1:] == [2, "3e-1", "x"]


def test_settings_style_flat_keys():
    # pySLAM settings files use flat dotted keys with trailing comments.
    data = load_yaml(
        "# comment\nDIRECT_SLAM.seed_convergence_sigma2: 3e-6  # inverse depth\n"
        "DIRECT_SLAM.grid_pad_cells: true\nCamera.fx: 718.856\nCamera.width: 1226\n"
    )
    assert data["DIRECT_SLAM.seed_convergence_sigma2"] == pytest.approx(3e-6)
    assert data["DIRECT_SLAM.grid_pad_cells"] is True
    assert data["Camera.fx"] == pytest.approx(718.856)
    assert data["Camera.width"] == 1226 and isinstance(data["Camera.width"], int)


def test_pyyaml_loaders_are_not_modified():
    # The resolver is added to subclasses only; plain PyYAML keeps YAML 1.1 behavior.
    assert yaml.safe_load("a: 3e-6")["a"] == "3e-6"
    assert yaml.load("a: 3e-6", Loader=yaml.FullLoader)["a"] == "3e-6"
    assert issubclass(FullLoader, yaml.FullLoader) and issubclass(SafeLoader, yaml.SafeLoader)


def test_safe_loader_rejects_python_tags():
    with pytest.raises(yaml.YAMLError):
        safe_load_yaml("a: !!python/object/apply:os.system ['true']")


def test_repository_settings_files_are_unchanged():
    # Every settings/config file loads to the same data as before, apart from values that
    # plain PyYAML left as exponent-only strings (none today).
    files = sorted((ROOT / "settings").glob("*.yaml")) + [ROOT / "config.yaml"]
    assert len(files) > 5
    for path in files:
        text = path.read_text(errors="ignore")
        try:
            before = yaml.load(text, Loader=yaml.FullLoader)
        except yaml.YAMLError:
            continue
        assert load_yaml(text) == before, path.name


def test_config_reads_exponent_floats(tmp_path):
    # End to end: Config hands `3e-6` from a settings file to the cores as a float.
    from pyslam.config import Config

    config_data = load_yaml((ROOT / "config.yaml").read_text())
    dataset_type = config_data["DATASET"]["type"]
    settings_path = ROOT / config_data[dataset_type]["settings"]
    settings = settings_path.read_text() + "\nDIRECT_SLAM.seed_convergence_sigma2: 3e-6\n"
    (tmp_path / "settings.yaml").write_text(settings)
    config_data[dataset_type]["settings"] = str(tmp_path / "settings.yaml")
    base_path = config_data[dataset_type].get("base_path")
    if isinstance(base_path, str) and not Path(base_path).is_absolute():
        config_data[dataset_type]["base_path"] = str(ROOT / base_path)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config_data))

    config = Config(config_path=str(tmp_path / "config.yaml"))
    value = config.cam_settings["DIRECT_SLAM.seed_convergence_sigma2"]
    assert isinstance(value, float) and value == pytest.approx(3e-6)
