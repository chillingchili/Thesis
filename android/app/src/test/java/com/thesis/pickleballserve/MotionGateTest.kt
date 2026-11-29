package com.thesis.pickleballserve

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class MotionGateTest {
    /** Five joints as (sin, cos) pairs at the given angle. */
    private fun pose(angle: Float) = FloatArray(10) { i ->
        if (i % 2 == 0) kotlin.math.sin(angle) else kotlin.math.cos(angle)
    }

    @Test fun firstPoseHasNoMotionAndStillPoseStaysZero() {
        val gate = MotionGate()
        assertEquals(0f, gate.motion(pose(0.3f), 0L, useRate = false), 0f)
        assertEquals(0f, gate.motion(pose(0.3f), 80L, useRate = false), 1e-6f)
    }

    @Test fun angleWrapUsesTheShortWayRound() {
        val gate = MotionGate()
        gate.motion(pose(3.1f), 0L, useRate = false)
        // 3.1 -> -3.1 is 0.083 rad across the wrap, not 6.2; the ring mean also holds the first 0.
        assertEquals((2f * Math.PI.toFloat() - 6.2f) / 2f, gate.motion(pose(-3.1f), 80L, useRate = false), 1e-4f)
    }

    @Test fun thresholdsStartAtFloorsAndRiseWithIdleNoise() {
        val gate = MotionGate(startFloor = 0.07f)
        assertEquals(0.07f, gate.startArm(), 1e-6f)
        assertEquals(0.05f, gate.endArm(), 1e-6f)
        repeat(200) { gate.adaptIdle(0.2f, 0.1f) }
        assertTrue(gate.startArm() > 0.2f)
        assertTrue(gate.endArm() < gate.startArm())
        assertTrue(gate.startArm() <= 0.5f)
        gate.reset()
        assertEquals(0.07f, gate.startArm(), 1e-6f)
    }

    @Test fun fullResWindowIsEvenIndicesAroundContactInRange() {
        assertEquals(listOf(0, 2, 4, 6), FullResPaddlePass.window(contact = 1, n = 8))
        assertEquals(listOf(6, 8, 10, 12, 14), FullResPaddlePass.window(contact = 10, n = 20))
        assertEquals(emptyList<Int>(), FullResPaddlePass.window(contact = -1, n = 20))
        assertEquals(emptyList<Int>(), FullResPaddlePass.window(contact = 20, n = 20))
    }
}
