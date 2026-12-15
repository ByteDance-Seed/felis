# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Deterministic definition XML for artifact-test doubles, not real OpenMM XML.

Artifact tests do not simulate a physical System. They still execute the real
checkpoint identity guard, so their doubles must expose stable definitions that
change when the represented model changes. This deliberately supports only the
small testkit object/value contract; unsupported objects fail rather than fall
back to address-dependent repr() or a constant placeholder fingerprint.
"""
import json
import math
import xml.etree.ElementTree as ET

from . import force as force_types
from .integrator import Integrator


def _value(value):
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Artifact definitions require finite numbers")
        return value
    if hasattr(value, "value_in_unit") and hasattr(value, "unit"):
        return {"value": _value(value.value_in_unit(value.unit)), "unit": str(value.unit)}
    if isinstance(value, (tuple, list)):
        return [_value(item) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _value(value[key]) for key in sorted(value)}
    raise TypeError(f"Unsupported artifact definition value: {type(value).__name__}")


def _definition(obj):
    # Import lazily: the package exports XmlSerializer after defining System.
    from . import System

    is_force = type(obj).__module__ == force_types.__name__
    if not isinstance(obj, (System, Integrator)) and not is_force:
        raise TypeError(f"Unsupported artifact definition object: {type(obj).__name__}")
    root = ET.Element(type(obj).__name__, {"artifactTestDouble": "true"})
    for name, value in sorted(vars(obj).items()):
        if isinstance(obj, System) and name == "_forces":
            forces = ET.SubElement(root, "Forces")
            for force in value:
                forces.append(_definition(force))
        else:
            # Named seed attributes intentionally match the production guard's
            # seed normalization, rather than hiding a seed inside a JSON blob.
            root.set(name, json.dumps(_value(value), sort_keys=True, separators=(",", ":")))
    return root


class XmlSerializer:
    @staticmethod
    def serialize(obj):
        return ET.tostring(_definition(obj), encoding="unicode")
