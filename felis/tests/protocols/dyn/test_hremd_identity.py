# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Compatibility identity is not checkpoint RNG state."""

import hashlib
import json

import numpy as np
import openmm as mm
from openmm import unit
import pytest

from felis.protocols.dyn import hremd_io as io
from felis.tests.protocols.dyn.test_hremd_resume import _manifest_kwargs, _manifest_replica


def _xml(kind="NvLangevinMiddleIntegrator", seed=123, **changes):
    fields = dict(type=kind, version="1", temperature="300", stepSize=".004", friction="1",
                  constraintTolerance="1e-05", integrationForceGroups="-1", comFrequency="100",
                  randomNumberSeed=str(seed))
    fields.update(changes)
    return "<Integrator " + " ".join(f'{k}="{v}"' for k, v in fields.items()) + "/>"


def _digest(xml):
    return hashlib.sha256(io._normalize_integrator_xml(xml).encode()).hexdigest()


@pytest.mark.parametrize("kind,attribute", [("LangevinMiddleIntegrator", "randomSeed"),
                                            ("NvLangevinMiddleIntegrator", "randomNumberSeed")])
def test_known_seed_is_normalized_with_xml_boundaries(kind, attribute):
    first = f'<Integrator type="{kind}" version="1" {attribute}="123" note="a&amp;b"/>'
    second = f"<Integrator note='a&amp;b'\n{attribute}='456' version='1' type='{kind}'></Integrator>"
    assert _digest(first) == _digest(second)
    assert "a&amp;b" in io._normalize_integrator_xml(first)


@pytest.mark.parametrize("field,value", [("temperature", "310"), ("stepSize", ".002"),
                                        ("friction", "2"), ("constraintTolerance", "1e-06"),
                                        ("comFrequency", "0"), ("integrationForceGroups", "1"),
                                        ("randomSeed", "9"), ("counter", "42")])
def test_nvidia_non_initial_seed_configuration_remains_identity(tmp_path, field, value):
    original = _digest(_xml())
    changed = _digest(_xml(**{field: value}))
    assert original != changed
    conn = io._open_records_db(tmp_path / "records.sqlite")
    try:
        manifest = {"format": 3, "replicas": [{"integrator_xml_sha256": original}]}
        io._prepare_run_manifest(conn, tmp_path, manifest, resume=False)
        requested = {"format": 3, "replicas": [{"integrator_xml_sha256": changed}]}
        with pytest.raises(RuntimeError, match="identity does not match"):
            io._prepare_run_manifest(conn, tmp_path, requested, resume=True)
    finally:
        conn.close()


@pytest.mark.parametrize("first,second", [
    (_xml(kind="UnknownIntegrator", seed=1), _xml(kind="UnknownIntegrator", seed=2)),
    (_xml(seed=1, version="99"), _xml(seed=2, version="99")),
    (_xml(seed=1).replace("Integrator ", "Other "), _xml(seed=2).replace("Integrator ", "Other ")),
    ('<Integrator type="NvLangevinMiddleIntegrator" randomNumberSeed="1"/>',
     '<Integrator type="NvLangevinMiddleIntegrator" randomNumberSeed="2"/>'),
    (_xml().replace("/>", '><RNG randomNumberSeed="1"/></Integrator>'),
     _xml().replace("/>", '><RNG randomNumberSeed="2"/></Integrator>')),
])
def test_unknown_types_versions_and_nested_state_are_not_filtered(first, second):
    assert _digest(first) != _digest(second)


@pytest.mark.parametrize("xml", ["<Integrator", '<Integrator type="x" type="y"/>',
                                '<!DOCTYPE Integrator [<!ENTITY seed "123">]><Integrator/>'])
def test_malformed_and_dtd_xml_rejected(xml):
    with pytest.raises(ValueError, match="XML"):
        io._normalize_integrator_xml(xml)


@pytest.mark.parametrize("change", [
    lambda r: r.integrator.setTemperature(310),
    lambda r: r.integrator.setStepSize(.002),
    lambda r: r.integrator.setFriction(2),
    lambda r: r.integrator.setConstraintTolerance(1e-6),
    lambda r: r.integrator.setIntegrationForceGroups(1),
    lambda r: r.system.addForce(mm.CMMotionRemover(5)),
    lambda r: r.system.setParticleMass(0, 13),
    lambda r: r.lambda_schedules.update(lambdaA_charge=[.5]),
])
def test_real_configuration_changes_reject_resume(tmp_path, change):
    replica = _manifest_replica(0, 123)
    manifest = io._build_run_manifest([replica], **_manifest_kwargs())
    conn = io._open_records_db(tmp_path / "records.sqlite")
    try:
        io._prepare_run_manifest(conn, tmp_path, manifest, resume=False)
        change(replica)
        requested = io._build_run_manifest([replica], **_manifest_kwargs())
        with pytest.raises(RuntimeError, match="identity does not match"):
            io._prepare_run_manifest(conn, tmp_path, requested, resume=True)
    finally:
        conn.close()


@pytest.mark.parametrize("nvidia", [False, True])
def test_manifest_saved_before_first_checkpoint_accepts_new_seed(tmp_path, monkeypatch, nvidia):
    replica = _manifest_replica(0, 123)
    if nvidia:
        original = io._serialize_openmm_object
        monkeypatch.setattr(io, "_serialize_openmm_object", lambda obj: (
            _xml(seed=obj.getRandomNumberSeed()) if isinstance(obj, mm.Integrator) else original(obj)))
    conn = io._open_records_db(tmp_path / "records.sqlite")
    try:
        manifest = io._build_run_manifest([replica], **_manifest_kwargs())
        io._prepare_run_manifest(conn, tmp_path, manifest, resume=False)
        replica.integrator.setRandomNumberSeed(456)
        requested = io._build_run_manifest([replica], **_manifest_kwargs())
        assert manifest == requested
        io._prepare_run_manifest(conn, tmp_path, requested, resume=True)
        assert io._discover_resume_state(conn, tmp_path, 1, 250) is None
    finally:
        conn.close()


def test_legacy_hash_only_manifest_refused_even_without_checkpoint(tmp_path):
    requested = io._build_run_manifest([_manifest_replica(0, 123)], **_manifest_kwargs())
    legacy = {**requested, "format": 2}
    conn = io._open_records_db(tmp_path / "records.sqlite")
    try:
        io._prepare_run_manifest(conn, tmp_path, legacy, resume=False)
        before = conn.execute("SELECT * FROM hremd_run_manifest").fetchall()
        with pytest.raises(RuntimeError, match="incompatible run identity format"):
            io._prepare_run_manifest(conn, tmp_path, requested, resume=True)
        assert conn.execute("SELECT * FROM hremd_run_manifest").fetchall() == before
    finally:
        conn.close()


@pytest.mark.parametrize("has_manifest", [False, True])
def test_uncommitted_checkpoint_is_not_used_as_rng_or_identity_evidence(tmp_path, has_manifest):
    conn = io._open_records_db(tmp_path / "records.sqlite")
    try:
        if has_manifest:
            original = io._build_run_manifest([_manifest_replica(0, 123)], **_manifest_kwargs())
            io._prepare_run_manifest(conn, tmp_path, original, resume=False)
        checkpoint = io._checkpoint_path(tmp_path, 0, 0)
        checkpoint.parent.mkdir()
        checkpoint.write_bytes(b"incomplete checkpoint from interrupted first generation")
        before = checkpoint.read_bytes()
        stored_rows = conn.execute("SELECT * FROM hremd_run_manifest").fetchall()
        requested = io._build_run_manifest([_manifest_replica(0, 456)], **_manifest_kwargs())
        if has_manifest:
            io._prepare_run_manifest(conn, tmp_path, requested, resume=True)
            assert io._discover_resume_state(conn, tmp_path, 1, 250) is None
        else:
            with pytest.raises(RuntimeError, match="no SQLite run manifest"):
                io._prepare_run_manifest(conn, tmp_path, requested, resume=True)
        assert conn.execute("SELECT * FROM hremd_run_manifest").fetchall() == stored_rows
        assert checkpoint.read_bytes() == before
    finally:
        conn.close()


@pytest.mark.parametrize("resume", [False, True])
def test_new_manifest_sql_format_matches_json(tmp_path, resume):
    requested = io._build_run_manifest([_manifest_replica(0, 123)], **_manifest_kwargs())
    conn = io._open_records_db(tmp_path / "records.sqlite")
    try:
        io._prepare_run_manifest(conn, tmp_path, requested, resume=resume)
        version, serialized = conn.execute("SELECT format, manifest_json FROM hremd_run_manifest").fetchone()
        assert version == json.loads(serialized)["format"] == 3
    finally:
        conn.close()


def test_previously_written_v3_with_sql_format_one_resumes_without_rewrite(tmp_path):
    requested = io._build_run_manifest([_manifest_replica(0, 123)], **_manifest_kwargs())
    conn = io._open_records_db(tmp_path / "records.sqlite")
    try:
        io._prepare_run_manifest(conn, tmp_path, requested, resume=False)
        with conn:
            conn.execute("UPDATE hremd_run_manifest SET format = 1")
        before = conn.execute("SELECT * FROM hremd_run_manifest").fetchall()
        io._prepare_run_manifest(conn, tmp_path, requested, resume=True)
        assert conn.execute("SELECT * FROM hremd_run_manifest").fetchall() == before
    finally:
        conn.close()


def test_openmm_binary_checkpoint_restores_rng_despite_new_initial_seed():
    """Real Reference-platform binary roundtrip, not NVIDIA GPU validation."""
    system = mm.System()
    system.addParticle(12)
    force = mm.CustomExternalForce("x*x+y*y+z*z")
    force.addParticle(0, [])
    system.addForce(force)
    platform = mm.Platform.getPlatformByName("Reference")
    integrator = mm.LangevinMiddleIntegrator(300, 1, .002)
    integrator.setRandomNumberSeed(123)
    context = mm.Context(system, integrator, platform)
    context.setPositions([[.1, 0, 0]])
    context.setVelocities([[0, 0, 0]])
    integrator.step(8)
    checkpoint = context.createCheckpoint()
    integrator.step(12)
    expected = context.getState(getPositions=True, getVelocities=True)
    del context, integrator
    integrator = mm.LangevinMiddleIntegrator(300, 1, .002)
    integrator.setRandomNumberSeed(456)
    context = mm.Context(system, integrator, platform)
    context.loadCheckpoint(checkpoint)
    assert context.getStepCount() == 8
    integrator.step(12)
    actual = context.getState(getPositions=True, getVelocities=True)
    np.testing.assert_array_equal(actual.getPositions(asNumpy=True).value_in_unit(unit.nanometer),
                                  expected.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
    np.testing.assert_array_equal(actual.getVelocities(asNumpy=True).value_in_unit(unit.nanometer/unit.picosecond),
                                  expected.getVelocities(asNumpy=True).value_in_unit(unit.nanometer/unit.picosecond))
    del context, integrator
