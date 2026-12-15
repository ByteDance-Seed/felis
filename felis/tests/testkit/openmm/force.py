# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

class Force:
    pass


class Discrete1DFunction:
    pass


class MonteCarloBarostat(Force):

    def __init__(self, pressure, temperature, frequency=25):
        self.pressure = pressure
        self.temperature = temperature
        self.frequency = frequency


class CMMotionRemover:
    pass


class NonbondedForce:
    pass


class CustomNonbondedForce:
    pass


class PeriodicTorsionForce:
    pass


class CustomBondForce:
    pass


class CustomCompoundBondForce:
    pass


class CustomExternalForce:
    pass

class CustomTorsionForce:
    pass
