import unittest

from spiketrace.domain import ActionEvent, ActionWindow
from spiketrace.events import (
    RallyStateMachineConfig,
    apply_rally_state_machine,
    merge_action_windows,
    merge_action_windows_with_provenance,
)


class MergeActionWindowsTests(unittest.TestCase):
    def test_provenance_does_not_reassign_windows_across_an_interruption(self):
        windows = [
            ActionWindow(0.0, 1.0, "attack", 0.9),
            ActionWindow(0.4, 1.4, "set", 0.8),
            ActionWindow(0.8, 1.8, "attack", 0.7),
        ]
        events, provenance = merge_action_windows_with_provenance(
            windows,
            video_id="match",
            model_version="test-v1",
            confidence_threshold=0.5,
            merge_gap_seconds=0.25,
        )
        self.assertEqual(
            [event.action for event in events], ["attack", "set", "attack"]
        )
        self.assertEqual(
            provenance,
            {"evt_000001": [0], "evt_000002": [1], "evt_000003": [2]},
        )
        self.assertEqual(
            len({index for values in provenance.values() for index in values}), 3
        )

    def test_provenance_excludes_windows_without_retained_event_membership(self):
        windows = [
            ActionWindow(0.0, 1.0, "background", 0.99),
            ActionWindow(0.0, 1.0, "serve", 0.4),
            ActionWindow(1.0, 1.0, "serve", 0.9),
            ActionWindow(2.0, 2.1, "set", 0.9),
            ActionWindow(3.0, 4.0, "serve", 0.9),
        ]
        _, provenance = merge_action_windows_with_provenance(
            windows,
            video_id="match",
            model_version="test-v1",
            confidence_threshold=0.5,
            min_event_seconds=0.2,
        )

        self.assertEqual(provenance, {"evt_000001": [4]})

    def test_filters_background_and_merges_adjacent_actions(self):
        windows = [
            ActionWindow(0.0, 1.0, "background", 0.99),
            ActionWindow(1.0, 2.0, "serve", 0.8),
            ActionWindow(1.5, 2.5, "serve", 0.6),
            ActionWindow(3.0, 4.0, "attack", 0.4),
        ]

        events = merge_action_windows(
            windows,
            video_id="match",
            model_version="test-v1",
            confidence_threshold=0.5,
            merge_gap_seconds=0.1,
        )

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].action, "serve")
        self.assertEqual(events[0].start_ms, 1000)
        self.assertEqual(events[0].end_ms, 2500)
        self.assertAlmostEqual(events[0].confidence, 0.7)
        self.assertEqual(events[0].event_id, "evt_000001")

    def test_keeps_separate_actions(self):
        windows = [
            ActionWindow(0.0, 1.0, "serve", 0.9),
            ActionWindow(1.0, 2.0, "receive", 0.8),
        ]
        events = merge_action_windows(
            windows,
            video_id="match",
            model_version="test-v1",
            confidence_threshold=0.5,
        )
        self.assertEqual([event.action for event in events], ["serve", "receive"])

    def test_uses_half_up_rounding_at_exact_half_millisecond(self):
        events, _ = merge_action_windows_with_provenance(
            [ActionWindow(0.0005, 1.0005, "serve", 0.9)],
            video_id="match",
            model_version="test-v1",
            confidence_threshold=0.5,
        )
        self.assertEqual((events[0].start_ms, events[0].end_ms), (1, 1001))


class RallyStateMachineTests(unittest.TestCase):
    def _event(
        self,
        event_id: str,
        action: str,
        start_s: float,
        end_s: float,
        confidence: float = 0.9,
    ) -> ActionEvent:
        return ActionEvent(
            video_id="match",
            event_id=event_id,
            start_ms=round(start_s * 1000),
            end_ms=round(end_s * 1000),
            action=action,
            confidence=confidence,
            team_side="near",
            player_number=None,
            status="predicted",
            model_version="visual-v1",
        )

    def test_resolves_visual_underhand_pass_using_half_court_rally_invariants(self):
        events = [
            # Rally 1: opponent serves -> our first touch is underhand_pass => receive
            self._event("evt_1", "underhand_pass", 10.0, 10.8, 0.92),
            self._event("evt_2", "set", 11.2, 11.8, 0.88),
            self._event("evt_3", "attack", 12.2, 12.9, 0.91),
            # Ball returns (gap >= 2.5s, < 5.0s): same rally -> underhand_pass => dig
            self._event("evt_4", "underhand_pass", 15.8, 16.5, 0.89),
            # Rally 2 (gap >= 5.0s): our own serve -> later underhand_pass => dig, NEVER receive
            self._event("evt_5", "serve", 25.0, 25.8, 0.95),
            self._event("evt_6", "block", 28.5, 29.1, 0.86),
            self._event("evt_7", "underhand_pass", 29.5, 30.2, 0.90),
            # Rally 3 (gap >= 5.0s): new rally first touch underhand_pass => receive again
            self._event("evt_8", "underhand_pass", 40.0, 40.7, 0.91),
        ]
        result = apply_rally_state_machine(events)
        self.assertEqual(
            [e.action for e in result.events],
            ["receive", "set", "attack", "dig", "serve", "block", "dig", "receive"],
        )
        self.assertTrue(all(e.status == "auto_accepted" for e in result.events))
        self.assertEqual(result.summary["auto_accepted_count"], 8)
        self.assertEqual(result.summary["needs_review_count"], 0)
        self.assertEqual(result.summary["reclassified_count"], 4)
        self.assertEqual(result.event_metadata["evt_5"]["rally_index"], 2)
        self.assertEqual(result.event_metadata["evt_7"]["raw_action"], "underhand_pass")

    def test_flags_conflicts_and_low_confidence_for_review(self):
        events = [
            # Our serve followed by legacy 7-class "receive" mid-rally -> reclassified to dig + needs_review
            self._event("evt_1", "serve", 1.0, 1.8, 0.92),
            self._event("evt_2", "receive", 4.5, 5.2, 0.90),
            # Low confidence set -> needs_review
            self._event("evt_3", "set", 5.6, 6.2, 0.65),
            # Repeated set in same possession -> needs_review
            self._event("evt_4", "set", 6.5, 7.0, 0.91),
            # 4th non-block touch in same possession -> excess_touches_in_possession
            self._event("evt_5", "attack", 7.3, 7.9, 0.91),
            # Attack directly into serve in < 1.5s -> invalid_transition_attack_to_serve
            self._event("evt_6", "serve", 8.4, 9.0, 0.93),
        ]
        result = apply_rally_state_machine(
            events, config=RallyStateMachineConfig(auto_accept_confidence=0.80)
        )
        by_id = {e.event_id: e for e in result.events}
        self.assertEqual(by_id["evt_1"].status, "auto_accepted")
        self.assertEqual(by_id["evt_2"].action, "dig")
        self.assertEqual(by_id["evt_2"].status, "needs_review")
        self.assertIn(
            "reclassified_receive_to_dig_mid_rally",
            result.event_metadata["evt_2"]["review_reasons"],
        )
        self.assertIn("low_confidence", result.event_metadata["evt_3"]["review_reasons"])
        self.assertIn(
            "repeated_set_in_possession",
            result.event_metadata["evt_4"]["review_reasons"],
        )
        self.assertIn(
            "excess_touches_in_possession",
            result.event_metadata["evt_5"]["review_reasons"],
        )
        self.assertIn(
            "invalid_transition_attack_to_serve",
            result.event_metadata["evt_6"]["review_reasons"],
        )

    def test_block_does_not_count_toward_three_touch_possession_limit(self):
        events = [
            self._event("evt_1", "block", 1.0, 1.5, 0.90),
            self._event("evt_2", "underhand_pass", 1.8, 2.3, 0.90),
            self._event("evt_3", "set", 2.6, 3.1, 0.90),
            self._event("evt_4", "attack", 3.4, 4.0, 0.90),
        ]
        result = apply_rally_state_machine(events)
        self.assertEqual([e.action for e in result.events], ["block", "dig", "set", "attack"])
        self.assertTrue(all(e.status == "auto_accepted" for e in result.events))


if __name__ == "__main__":
    unittest.main()
