package com.thesis.pickleballserve

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2

/**
 * Motion signal and adaptive thresholds for the serve gate (analysis worker only).
 * Idle stats (EMA mean/dev of standing pose noise) are re-measured while idle, so
 * the start threshold adapts to this device and person and noise can never keep
 * the gate stuck open.
 */
class MotionGate(private val startFloor: Float = 0.07f) {
    private var idleMean = 0f
    private var idleDev = 0.02f
    private var lastAngles: FloatArray? = null
    private val rate = MotionRate()
    private val ring = FloatArray(5)
    private var ringIdx = 0
    private var ringCount = 0

    fun reset() {
        idleMean = 0f; idleDev = 0.02f; lastAngles = null; rate.reset()
        ring.fill(0f); ringIdx = 0; ringCount = 0
    }

    /** Motion for one pose: time-normalized rate, or (legacy) a 5-frame rolling mean. */
    fun motion(feats: FloatArray, timestampMs: Long, useRate: Boolean): Float {
        val displacement = displacement(feats)
        return if (useRate) rate.update(displacement, timestampMs) else smooth(displacement)
    }

    /** Feed standing noise into the idle stats at the given EMA rate. */
    fun adaptIdle(motion: Float, rate: Float) {
        idleMean += rate * (motion - idleMean)
        idleDev += rate * (abs(motion - idleMean) - idleDev)
    }

    /** Start trigger: comfortably above measured idle noise. */
    fun startArm(): Float = startFloor.coerceAtLeast(idleMean + 3f * idleDev).coerceAtMost(0.5f)

    /** End threshold: lower than start (hysteresis) but still above idle mean. */
    fun endArm(): Float = 0.05f.coerceAtLeast(idleMean + 1.5f * idleDev).coerceAtMost(0.5f)

    /** Per-joint mean |wrapped delta angle| from the previous frame, radians. */
    private fun displacement(feats: FloatArray): Float {
        val angles = FloatArray(5) { k -> atan2(feats[k * 2], feats[k * 2 + 1]) }
        val prev = lastAngles
        lastAngles = angles
        if (prev == null) return 0f
        var sum = 0f
        for (k in 0 until 5) {
            var d = angles[k] - prev[k]
            while (d > PI) d -= 2f * PI.toFloat()
            while (d < -PI) d += 2f * PI.toFloat()
            sum += abs(d)
        }
        return sum / 5f
    }

    private fun smooth(inst: Float): Float {
        ring[ringIdx] = inst
        ringIdx = (ringIdx + 1) % ring.size
        if (ringCount < ring.size) ringCount++
        var acc = 0f
        for (i in 0 until ringCount) acc += ring[i]
        return acc / ringCount
    }
}
