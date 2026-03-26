"""Tests for drift monitoring."""

import pytest
from rm.drift import DriftMonitor, DriftAlarm


class TestDriftMonitor:
    def test_init(self):
        dm = DriftMonitor()
        assert dm.episode_count == 0
        assert not dm.in_drift
        assert dm.baseline_qerr is None

    def test_baseline_established(self):
        dm = DriftMonitor()
        # Feed BASELINE_WINDOW queries to establish baseline
        for i in range(dm.BASELINE_WINDOW):
            dm.record(0.1)
        assert dm.baseline_qerr is not None
        assert abs(dm.baseline_qerr - 0.1) < 0.01

    def test_no_alarm_stable(self):
        dm = DriftMonitor()
        # Establish baseline
        for i in range(100):
            alarm = dm.record(0.1)
            if alarm:
                pytest.fail("Unexpected alarm during stable phase")

    def test_alarm_on_drift(self):
        dm = DriftMonitor()
        # Establish baseline with low qerr
        for i in range(dm.BASELINE_WINDOW):
            dm.record(0.1)

        # Now send high qerr
        alarm_triggered = False
        for i in range(dm.WINDOW_SIZE + 10):
            alarm = dm.record(0.5)  # 5x baseline
            if alarm:
                alarm_triggered = True
                break
        assert alarm_triggered
        assert dm.in_drift

    def test_drift_recovery(self):
        dm = DriftMonitor()
        # Establish baseline
        for i in range(dm.BASELINE_WINDOW):
            dm.record(0.1)
        # Drift
        for i in range(dm.WINDOW_SIZE + 10):
            dm.record(0.5)
        assert dm.in_drift

        # Recovery
        for i in range(dm.WINDOW_SIZE + 10):
            dm.record(0.1)
        assert not dm.in_drift

    def test_baseline_reset(self):
        dm = DriftMonitor()
        for i in range(dm.BASELINE_WINDOW):
            dm.record(0.1)
        old_baseline = dm.baseline_qerr

        # Record different values then reset
        for i in range(dm.WINDOW_SIZE):
            dm.record(0.2)
        dm.reset_baseline()
        assert dm.baseline_qerr != old_baseline

    def test_cooldown_between_alarms(self):
        dm = DriftMonitor()
        for i in range(dm.BASELINE_WINDOW):
            dm.record(0.1)

        alarm_count = 0
        for i in range(100):
            alarm = dm.record(0.5)
            if alarm:
                alarm_count += 1

        # Should be rate-limited by COOLDOWN_QUERIES
        max_expected = (100 // dm.COOLDOWN_QUERIES) + 1
        assert alarm_count <= max_expected

    def test_get_stats(self):
        dm = DriftMonitor()
        dm.record(0.1)
        stats = dm.get_stats()
        assert "episode" in stats
        assert "baseline_qerr" in stats
        assert "in_drift" in stats
        assert "alarm_count" in stats
