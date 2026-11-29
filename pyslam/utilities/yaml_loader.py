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

import re

import yaml

# PyYAML follows YAML 1.1, whose float pattern requires a decimal point: `3e-6` and `1E5`
# load as strings, and a numeric setting written that way silently falls back to its
# default downstream. This pattern is PyYAML's float resolver with the decimal point made
# optional before an exponent (YAML 1.2 behavior). Integers without an exponent stay ints.
_FLOAT_PATTERN = re.compile(
    r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
    |[-+]?(?:[0-9][0-9_]*)[eE][-+]?[0-9]+
    |\.[0-9_]+(?:[eE][-+]?[0-9]+)?
    |[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*
    |[-+]?\.(?:inf|Inf|INF)
    |\.(?:nan|NaN|NAN))$""",
    re.X,
)


def _with_exponent_floats(base):
    """A loader class derived from `base` that also resolves exponent-only floats."""

    class Loader(base):
        pass

    # add_implicit_resolver copies the inherited resolver table before changing it, so
    # the PyYAML base loaders are left untouched.
    Loader.add_implicit_resolver("tag:yaml.org,2002:float", _FLOAT_PATTERN, list("-+0123456789."))
    Loader.__name__ = f"{base.__name__}WithExponentFloats"
    return Loader


# Drop-in replacements for yaml.FullLoader and yaml.SafeLoader.
FullLoader = _with_exponent_floats(yaml.FullLoader)
SafeLoader = _with_exponent_floats(yaml.SafeLoader)


def load_yaml(stream):
    """yaml.load(stream, Loader=yaml.FullLoader), but `3e-6` loads as a float."""
    return yaml.load(stream, Loader=FullLoader)


def safe_load_yaml(stream):
    """yaml.safe_load(stream), but `3e-6` loads as a float."""
    return yaml.load(stream, Loader=SafeLoader)
