# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

class Integrator:

    def __init__(self, stepSize=None):
        self.stepSize = stepSize
        self.constraintTolerance = 1e-5

    def setConstraintTolerance(self, tol):
        self.constraintTolerance = tol

    def setStepSize(self, stepSize):
        self.stepSize = stepSize


class LangevinMiddleIntegrator(Integrator):

    def __init__(self, temperature, frictionCoeff, stepSize):
        super().__init__(stepSize)
        self.temperature = temperature
        self.friction = frictionCoeff
        self.randomSeed = 0

    def setRandomNumberSeed(self, seed):
        self.randomSeed = seed

    def setTemperature(self, temp):
        self.temperature = temp


class BrownianIntegrator(Integrator):

    def __init__(self, temperature, frictionCoeff, stepSize):
        super().__init__(stepSize)
        self.temperature = temperature
        self.friction = frictionCoeff


class CustomIntegrator(Integrator):

    def __init__(self, stepSize):
        super().__init__(stepSize)

    def addGlobalVariable(self, name, initialValue):
        return

    def addComputeSum(self, variable, expression):
        return

    def addComputeGlobal(self, variable, expression):
        return

    def addComputePerDof(self, variable, expression):
        return

    def beginIfBlock(self, condition):
        return

    def endBlock(self):
        return

    def addConstrainVelocities(self):
        return

    def addConstrainPositions(self):
        return
