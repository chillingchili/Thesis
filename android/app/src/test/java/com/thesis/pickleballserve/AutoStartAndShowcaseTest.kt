package com.thesis.pickleballserve

import com.thesis.pickleballserve.AutoStartCountdown.Tick
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AutoStartAndShowcaseTest {
    @Test fun holdThenCountdownSpeaksEachNumberOnceThenGoes() {
        val c = AutoStartCountdown()
        c.arm(0L)
        assertEquals(Tick.Wait, c.tick(500L, true))
        assertEquals(Tick.Count(3, speak = true), c.tick(1000L, true))
        assertEquals(Tick.Count(3, speak = false), c.tick(1200L, true))
        assertEquals(Tick.Count(2, speak = true), c.tick(2100L, true))
        assertEquals(Tick.Go, c.tick(4000L, true))
        assertTrue(c.reset())
        assertFalse(c.armed)
    }

    @Test fun shortFramingDropIsForgivenLongOneCancels() {
        val c = AutoStartCountdown()
        c.arm(0L)
        assertEquals(Tick.Wait, c.tick(200L, false))
        assertEquals(Tick.Wait, c.tick(600L, false)) // 400 ms bad: still inside grace
        assertEquals(Tick.Wait, c.tick(800L, true))  // back in: grace resets
        assertEquals(Tick.Wait, c.tick(900L, false))
        assertEquals(Tick.Cancel, c.tick(1301L, false))
        assertFalse(c.reset()) // never reached the countdown
    }

    @Test fun showcaseAdvancesOnVerdictGapOrTimeoutAndStops() {
        val s = ShowcaseRun()
        assertFalse(s.running)
        s.start(ShowcaseRun.CLIPS)
        assertEquals("C002.mp4", s.clip)
        assertFalse(s.readyToAdvance(3000L))
        s.verdictShown = true
        assertFalse(s.readyToAdvance(2499L))
        assertTrue(s.readyToAdvance(2500L))
        assertTrue(s.advance()); assertTrue(s.advance())
        assertEquals("C023.mp4", s.clip)
        s.verdictShown = false
        assertTrue(s.readyToAdvance(15000L))
        assertFalse(s.advance())
        s.stop()
        assertFalse(s.running)
        assertEquals(null, s.clip)
    }
}
