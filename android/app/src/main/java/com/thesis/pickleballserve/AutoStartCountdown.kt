package com.thesis.pickleballserve

/**
 * Hands-free start timing: hold still ~1 s inside the outline, then a 3 s countdown.
 * Leaving the outline for longer than the grace period cancels. Times are uptime ms;
 * the activity owns the UI side (speech, status, switching to LIVE).
 */
class AutoStartCountdown(
    private val holdMs: Long = 1000L,
    private val countdownMs: Long = 3000L,
    private val graceMs: Long = 400L,
) {
    sealed interface Tick {
        object Cancel : Tick
        object Wait : Tick
        data class Count(val left: Int, val speak: Boolean) : Tick
        object Go : Tick
    }

    private var okSinceMs = 0L
    private var badSinceMs = 0L
    private var endMs = 0L
    private var lastSpoken = -1

    val armed get() = okSinceMs != 0L

    fun arm(now: Long) { okSinceMs = now }

    fun tick(now: Long, framingOk: Boolean): Tick {
        // Grace period: one jittery frame at the outline edge must not reset the countdown.
        if (!framingOk) {
            if (badSinceMs == 0L) badSinceMs = now
            if (now - badSinceMs > graceMs) return Tick.Cancel
        } else badSinceMs = 0L
        if (now - okSinceMs < holdMs) return Tick.Wait
        if (endMs == 0L) endMs = now + countdownMs
        val left = ((endMs - now + 999) / 1000).toInt()
        if (left <= 0) return Tick.Go
        val speak = left != lastSpoken
        lastSpoken = left
        return Tick.Count(left, speak)
    }

    /** Returns whether a countdown was running. */
    fun reset(): Boolean {
        val wasCounting = endMs != 0L
        okSinceMs = 0L; badSinceMs = 0L; endMs = 0L; lastSpoken = -1
        return wasCounting
    }
}
