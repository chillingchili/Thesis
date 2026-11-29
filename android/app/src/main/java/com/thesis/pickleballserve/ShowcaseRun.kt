package com.thesis.pickleballserve

import java.io.File

/**
 * Showcase demo state: recorded serves through the live path, hands-free.
 * One clip per displayable output (corrective, partial, low-confidence), so a
 * screen recording shows the normal app analyzing and inferring without a player.
 * C002 is the only live-path clip with a measured paddle angle plus substantive
 * feedback (OPTIMAL in the GPU audit); C005 partial is stable on both backends;
 * C023 has twice the frames of C014 and stays substantive under both backends
 * (CPU low-confidence, GPU corrective-uncertain). Live outputs can still vary
 * slightly run to run with motion-gate timing.
 */
class ShowcaseRun {
    var queue: List<String> = emptyList()
        private set
    /** Written on the UI thread, read by the analysis worker. */
    @Volatile var index = -1
        private set
    var verdictShown = false

    val running get() = index >= 0
    val clip get() = queue.getOrNull(index)

    fun start(clips: List<String>) { queue = clips; index = 0 }

    /** Moves to the next clip; false once the queue is done. */
    fun advance(): Boolean = ++index < queue.size

    fun stop() { index = -1; queue = emptyList(); verdictShown = false }

    /** Advance on verdict (kept on screen [GAP_MS]); a serve that never completes still advances at [TIMEOUT_MS]. */
    fun readyToAdvance(elapsedMs: Long) = (verdictShown && elapsedMs >= GAP_MS) || elapsedMs >= TIMEOUT_MS

    companion object {
        val CLIPS = listOf("C002.mp4", "C005.mp4", "C023.mp4")
        const val GAP_MS = 2500L
        const val TIMEOUT_MS = 15000L
        fun available(dir: File) = CLIPS.filter { File(dir, it).isFile }
    }
}
