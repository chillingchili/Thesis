package com.thesis.pickleballserve

import android.graphics.Bitmap
import android.graphics.PointF
import android.media.MediaMetadataRetriever
import android.os.Build
import android.os.SystemClock
import android.util.Log
import java.io.File
import java.util.concurrent.ConcurrentLinkedQueue

/**
 * Showcase/research second paddle pass: when the live worker measured nothing,
 * re-decode the contact window of the replayed clip at source resolution and run
 * the same detector through PaddleStream.addWindow, so the angles land in the
 * verdict's window. Mirrors CoreLatencyBenchmark's two-pass (contact +/-5 usable
 * frames, even stride, one forward batch so pixels match).
 *
 * Bookkeeping: every real replay frame submitted to pose queues its source index
 * ([queueSource]); the pose callback pops it ([pollSource]) and, when PaddleStream
 * takes a usable frame, records it ([recordUsable]) so the records stay parallel
 * to PaddleStream's usable-frame sequence.
 */
class FullResPaddlePass {
    /** Clip being replayed by the showcase; null falls back to the research replay. */
    @Volatile var clipFile: File? = null
    private val srcQueue = ConcurrentLinkedQueue<Int>()
    private val usableSrc = ArrayList<Int>()
    private val usableWrist = ArrayList<PointF>()

    fun queueSource(srcIndex: Int) { srcQueue.add(srcIndex) }
    fun pollSource(): Int? = srcQueue.poll()

    fun recordUsable(srcIndex: Int, wrist: PointF) {
        synchronized(usableSrc) { usableSrc.add(srcIndex); usableWrist.add(wrist) }
    }

    /** Clears are called from the UI thread between clips and from the worker per serve. */
    fun clear() {
        srcQueue.clear()
        synchronized(usableSrc) { usableSrc.clear(); usableWrist.clear() }
    }

    /** Runs synchronously on the analysis worker; trailing replay frames are idle and cannot retrigger. */
    fun run(stream: PaddleStream, file: File) {
        if (stream.computeForFeedback() != null) return
        // Snapshot under lock: clears run on the UI thread between clips.
        data class WinFrame(val usable: Int, val src: Int, val wrist: PointF)
        val frames: List<WinFrame> = synchronized(usableSrc) {
            val n = usableSrc.size
            if (n == 0 || usableWrist.size != n) return
            val contact = try { stream.contactFrame() } catch (_: Exception) { return }
            window(contact, n).map { WinFrame(it, usableSrc[it], usableWrist[it]) }
        }
        if (frames.isEmpty()) return
        if (Build.VERSION.SDK_INT < 28) return
        val start = SystemClock.uptimeMillis()
        var measured = 0
        var contact = -1
        val retriever = MediaMetadataRetriever()
        try {
            retriever.setDataSource(file.absolutePath)
            contact = try { stream.contactFrame() } catch (_: Exception) { -1 }
            val srcFirst = frames.first().src
            val srcLast = frames.last().src
            if (srcFirst < 0 || srcLast < srcFirst) return
            val params = MediaMetadataRetriever.BitmapParams().apply { preferredConfig = Bitmap.Config.ARGB_8888 }
            val batch = retriever.getFramesAtIndex(srcFirst, srcLast - srcFirst + 1, params)
            try {
                for (f in frames) {
                    val bmp = batch.getOrNull(f.src - srcFirst) ?: continue
                    stream.addWindow(f.usable, f.wrist.x, f.wrist.y, bmp)
                }
            } finally {
                for (b in batch) runCatching { if (!b.isRecycled) b.recycle() }
            }
            measured = if (stream.computeForFeedback() != null) 1 else 0
        } catch (e: Exception) {
            Log.w("FullResPaddlePass", "Full-res paddle pass failed; keeping live result", e)
        } finally {
            runCatching { retriever.release() }
        }
        Log.i("LiveLatency", "showcase_paddle_pass2 contact=$contact window=${frames.size} measured=$measured ms=${SystemClock.uptimeMillis() - start}")
    }

    companion object {
        /** Usable-frame indices in contact +/-5, even stride; empty when contact is out of range. */
        fun window(contact: Int, n: Int): List<Int> =
            if (contact < 0 || contact >= n) emptyList()
            else ((contact - 5)..(contact + 5)).filter { it in 0 until n && it % 2 == 0 }
    }
}
