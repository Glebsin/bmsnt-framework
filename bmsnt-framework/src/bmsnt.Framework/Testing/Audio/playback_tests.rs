//! Live-playback tests: the scheduler is pure logic (frames in, frames out), so
//! every transport, preroll, lookahead and queue-pressure rule is checked
//! without a device — including a sink that refuses pushes like a full ring.

mod playback {
    use crate::audio::playback::{Due, Now, Playback, Silence, Sink, State, LOOKAHEAD_FRAMES_MS};
    use crate::audio::queue::PlayError;

    const RATE: u32 = 48_000;

    /// Stands in for `Engine`: records what was queued and can refuse pushes.
    #[derive(Default)]
    struct FakeSink {
        sent: Vec<(u64, u64)>,
        silences: usize,
        /// refuse this many `send` calls with `QueueFull` before accepting
        fail_sends: usize,
        /// refuse this many `silence` calls before accepting
        fail_silences: usize,
    }

    impl Sink for FakeSink {
        fn send(&mut self, due: Due) -> Result<(), PlayError> {
            if self.fail_sends > 0 {
                self.fail_sends -= 1;
                return Err(PlayError::QueueFull);
            }
            self.sent.push((due.at_frame, due.sound_id));
            Ok(())
        }

        fn silence(&mut self) -> Result<(), PlayError> {
            if self.fail_silences > 0 {
                self.fail_silences -= 1;
                return Err(PlayError::QueueFull);
            }
            self.silences += 1;
            Ok(())
        }
    }

    fn playing(frames: &[u64]) -> Playback {
        let mut playback = Playback::new(RATE);
        playback.load_frames(frames);
        playback
    }

    fn start(playback: &mut Playback, played: u64, buffered: u64) -> Now {
        let now = Now::new(played, played + buffered);
        playback.start(now);
        now
    }

    /// Frames of playback until an event at `chart_frame` enters the lookahead
    /// window: `X <= head + LOOKAHEAD`.
    fn played_when_due(playback: &Playback, now: Now, chart_frame: u64) -> u64 {
        let origin = now.played as i64 - playback.chart_frame(now.played);
        (origin + chart_frame as i64 - LOOKAHEAD_FRAMES_MS as i64 * RATE as i64 / 1000).max(0)
            as u64
    }

    fn due_frame(playback: &mut Playback, now: Now) -> Option<u64> {
        let due = playback.poll(now)?;
        let frame = due.at_frame;
        playback.commit(due);
        Some(frame)
    }

    #[test]
    fn chart_time_zero_sits_in_the_future_so_the_first_event_is_queued_in_time() {
        let mut playback = playing(&[0]);
        let now = start(&mut playback, 50_000, 1_000);
        let preroll = playback.preroll_frames(now);

        assert_eq!(
            playback.chart_frame(now.played),
            -(preroll as i64),
            "chart time must be negative during preparation"
        );
        assert!(
            preroll >= 1_000 + 480,
            "the preroll covers the buffer in flight and one period: {preroll}"
        );

        // the event enters the window one lookahead before chart time 0, never
        // behind the write head
        let due_at = played_when_due(&playback, now, 0);
        let at = Now::new(due_at, due_at + 1_000);
        let due = playback
            .poll(at)
            .expect("the first event is due during preroll");
        assert!(!due.late, "preroll makes the first event on time");
        assert_eq!(
            due.at_frame,
            at.head + (now.played + preroll - at.played),
            "its frame is where chart time 0 will be audible"
        );
        assert!(due.at_frame > at.head, "never written behind the head");
        playback.commit(due);

        let at_zero = Now::new(now.played + preroll, now.head + preroll);
        assert_eq!(playback.chart_seconds(at_zero.played), 0.0);
    }

    /// The preroll covers the buffer in flight at any depth, so the first event
    /// is never late and its frame is always ahead of the write head.
    #[test]
    fn the_first_event_is_never_late_at_any_buffer_depth() {
        for buffered in [0u64, 480, 960, 1_533] {
            let mut playback = playing(&[0, 24_000]);
            playback.set_period(480);
            let now = start(&mut playback, 100_000, buffered);
            let preroll = playback.preroll_frames(now);
            assert!(
                preroll >= buffered + 480,
                "preroll {preroll} must cover the {buffered} buffered frames"
            );

            let due_at = played_when_due(&playback, now, 0);
            let at = Now::new(due_at, due_at + buffered);
            let due = playback
                .poll(at)
                .expect("first event is due before chart 0");
            assert!(!due.late, "buffered {buffered}: the first event is on time");
            assert!(
                due.at_frame > at.head,
                "buffered {buffered}: target must be ahead of the write head"
            );
            playback.commit(due);
        }
    }

    /// Every event keeps the same `head - played` offset in its target: the
    /// chart frame is mapped one-to-one onto the playback timeline.
    #[test]
    fn event_frames_follow_the_chart_without_a_constant_offset() {
        let mut playback = playing(&[0, 24_000, 48_000, 96_000]);
        let now = start(&mut playback, 50_000, 1_000);
        let origin = now.played as i64 + playback.preroll_frames(now) as i64;

        for (index, chart_frame) in [0u64, 24_000, 48_000].into_iter().enumerate() {
            let played = played_when_due(&playback, now, chart_frame);
            let at = Now::new(played, played + 1_000);
            let due = playback.poll(at).expect("event is due");
            assert_eq!(
                due.at_frame as i64 - (origin + chart_frame as i64),
                1_000,
                "event {index} must sit exactly on its chart frame plus the buffer in flight"
            );
            assert!(!due.late, "an event reached in time is not late");
            playback.commit(due);
        }

        // the 2 s event is not inside the window yet — that is the lookahead
        // doing its job, not a delay in the target frame
        let due_at = played_when_due(&playback, now, 96_000);
        let not_yet = Now::new(due_at - 1, due_at - 1 + 1_000);
        assert_eq!(playback.poll(not_yet), None);
        assert_eq!(playback.stats().queued, 3);
    }

    #[test]
    fn the_window_opens_exactly_one_lookahead_ahead() {
        let mut playback = playing(&[96_000]);
        let now = start(&mut playback, 50_000, 1_000);
        let origin = now.played + playback.preroll_frames(now);
        let target = origin + 96_000 + 1_000;

        let at_played = target - 1_000 - 4_800;
        let before = Now::new(at_played - 1, at_played + 1_000 - 1);
        assert_eq!(playback.poll(before), None);
        let at = Now::new(at_played, at_played + 1_000);
        assert_eq!(due_frame(&mut playback, at), Some(target));
    }

    #[test]
    fn a_late_event_is_queued_now_and_counted() {
        let mut playback = playing(&[0]);
        let now = start(&mut playback, 50_000, 1_000);
        // playback has moved well past where the event belongs
        let late = Now::new(
            now.played + playback.preroll_frames(now) + 10_000,
            now.head + playback.preroll_frames(now) + 10_000,
        );
        let due = playback.poll(late).expect("a late event still plays");
        assert!(due.late, "the event is behind the write head");
        assert_eq!(due.at_frame, late.head, "it plays as soon as possible");
        playback.commit(due);
        assert_eq!(playback.stats().late, 1);
        assert_eq!(playback.stats().queued, 1);
        assert_eq!(playback.stats().lost, 0, "nothing is dropped");
    }

    /// The real queue-full path: `pump` sees `QueueFull` from the sink, keeps
    /// the cursor, and sends exactly the same event once the queue drains.
    #[test]
    fn a_full_queue_defers_the_event_instead_of_losing_it() {
        let mut playback = playing(&[0, 10]);
        let now = start(&mut playback, 0, 1_000);
        // the first event is due only once the window opens
        let due_at = played_when_due(&playback, now, 0);
        let at = Now::new(due_at, due_at + 1_000);

        let mut sink = FakeSink {
            fail_sends: 2,
            ..Default::default()
        };
        playback.pump(&mut sink, at);
        assert!(sink.sent.is_empty(), "nothing was accepted");
        assert_eq!(playback.stats().queued, 0);
        assert_eq!(playback.stats().deferred, 1, "the deferral is counted");
        assert_eq!(playback.stats().remaining, 2, "the cursor did not move");

        playback.pump(&mut sink, at);
        assert!(sink.sent.is_empty(), "still refused");
        assert_eq!(playback.stats().remaining, 2);

        // the ring drains: the same event goes out first, exactly once
        playback.pump(&mut sink, at);
        assert_eq!(sink.sent.len(), 1, "the deferred event was sent once");
        assert_eq!(sink.sent[0].1, 0, "and it is the same event");

        // the following event needs ten more frames of window
        let later = Now::new(at.played + 10, at.head + 10);
        playback.pump(&mut sink, later);
        assert_eq!(sink.sent.len(), 2, "both due events were queued");
        assert_eq!(sink.sent[1].1, 10);
        assert_eq!(sink.sent[1].0, sink.sent[0].0 + 10);
        assert_eq!(playback.stats().queued, 2);
        assert_eq!(playback.stats().lost, 0);
        assert_eq!(playback.stats().remaining, 0);

        // a further tick queues nothing and duplicates nothing
        playback.pump(&mut sink, later);
        assert_eq!(sink.sent.len(), 2);
    }

    /// The mixer applied an ordered `StopAll` at `from_head`: report it in the
    /// snapshot the transport reads.
    fn silenced(now: Now, from_head: u64) -> Now {
        Now {
            silence: Silence {
                count: now.silence.count + 1,
                from_head: Some(from_head),
            },
            ..now
        }
    }

    #[test]
    fn a_pause_waits_for_the_buffer_tail_and_settles_where_the_sound_stopped() {
        let mut playback = playing(&[0, 48_000, 96_000]);
        let started = start(&mut playback, 0, 1_000);
        let mut sink = FakeSink::default();
        let preroll = playback.preroll_frames(started);

        // 1 s of chart time, i.e. past the preroll
        let at_one_second = Now::new(preroll + 48_000, started.head + preroll + 48_000);
        let before = playback.chart_seconds(at_one_second.played);
        assert!(
            (before - 1.0).abs() < 1e-9,
            "chart time is 1 s, got {before}"
        );

        assert!(playback.pause(&mut sink, at_one_second));
        assert_eq!(sink.silences, 1);
        assert!(
            matches!(playback.state(), State::Pausing { .. }),
            "the pause is not complete until the tail has played: {:?}",
            playback.state()
        );

        // while the barrier has not been applied, nothing new is queued
        playback.pump(&mut sink, at_one_second);
        assert!(sink.sent.is_empty(), "no events while pausing");

        // the mixer reports that silence starts two blocks later
        let silence_head = at_one_second.head + 960;
        let reported = silenced(at_one_second, silence_head);

        // still one buffer away from that frame: keep waiting
        let waiting = Now::new(reported.played + 100, reported.head + 100);
        playback.advance(waiting);
        assert!(matches!(playback.state(), State::Pausing { .. }));

        // the clock reaches the frame where the mixer started writing silence
        let silence_played = silence_head - (reported.head - reported.played);
        let reached = Now {
            played: silence_played,
            head: silence_head,
            silence: reported.silence,
        };
        playback.advance(reached);
        assert_eq!(playback.state(), State::Paused);

        // the chart position is taken where the sound actually stopped, which
        // is *later* than the request position by the tail
        let settled = playback.chart_seconds(silence_played);
        let tail = (silence_played as f64 - at_one_second.played as f64) / RATE as f64;
        assert!(
            (settled - (before + tail)).abs() < 1e-9,
            "paused at {settled}, expected {} (1 s + {tail} s of tail)",
            before + tail
        );
        assert!(tail > 0.0, "the buffer tail must delay the pause point");

        // resume prepares again and reaches the settled position exactly
        let resumed = Now::new(silence_played + 24_000, silence_head + 24_000);
        playback.resume(resumed);
        assert_eq!(playback.state(), State::Playing);
        let at_settled = Now::new(
            resumed.played + playback.preroll_frames(resumed),
            resumed.head + playback.preroll_frames(resumed),
        );
        assert!(
            (playback.chart_seconds(at_settled.played) - settled).abs() < 1e-9,
            "the chart must continue from the settled position"
        );

        // no event is duplicated or lost by the pause
        assert_eq!(playback.stats().lost, 0);
        assert!(
            playback.stats().remaining >= 1,
            "events after the pause are still queued"
        );
    }

    #[test]
    fn an_event_exactly_on_the_silence_frame_is_kept_for_the_resume() {
        let mut playback = playing(&[0, 48_000]);
        start(&mut playback, 0, 1_000);
        let mut sink = FakeSink::default();

        // pause exactly at the frame of the second event
        let origin = playback.chart_origin();
        let event_frame = origin as u64 + 48_000;
        let at_event = Now::new(event_frame, event_frame + 1_000);
        assert!(playback.pause(&mut sink, at_event));

        // the mixer silences from exactly that frame: nothing after it played
        let reported = silenced(at_event, event_frame + 1_000);
        let silence_played = reported.silence.from_head.unwrap() - 1_000;
        playback.advance(Now {
            played: silence_played,
            head: reported.silence.from_head.unwrap(),
            silence: reported.silence,
        });

        assert_eq!(playback.state(), State::Paused);
        assert_eq!(
            playback.stats().remaining,
            1,
            "the event on the silence frame was never heard and must stay queued"
        );
        assert_eq!(playback.next_event_frame(), Some(48_000));

        let resumed = Now::new(silence_played + 24_000, reported.head + 24_000);
        playback.resume(resumed);
        let due_at = Now::new(
            resumed.played + playback.preroll_frames(resumed),
            resumed.head + playback.preroll_frames(resumed),
        );
        let due = playback
            .poll(due_at)
            .expect("the boundary event plays after resume");
        assert_eq!(due.sound_id, 48_000);
        playback.commit(due);
        assert_eq!(playback.stats().queued, 1, "exactly once");
    }

    #[test]
    fn a_pause_that_cannot_be_queued_leaves_the_transport_playing() {
        let mut playback = playing(&[0]);
        let now = start(&mut playback, 0, 1_000);
        let mut sink = FakeSink {
            fail_silences: 1,
            ..Default::default()
        };
        assert!(!playback.pause(&mut sink, now), "the pause was refused");
        assert_eq!(playback.state(), State::Playing, "nothing half-happened");
        assert!(playback.pause(&mut sink, now), "the retry succeeds");
        assert!(matches!(playback.state(), State::Pausing { .. }));
    }

    #[test]
    fn conflicting_transport_commands_do_not_stack() {
        let mut playback = playing(&[0, 48_000]);
        let now = start(&mut playback, 0, 1_000);
        let mut sink = FakeSink::default();

        assert!(playback.pause(&mut sink, now));
        // a second pause while pausing changes nothing and sends no new silence
        assert!(playback.pause(&mut sink, now));
        assert_eq!(sink.silences, 1, "no second barrier");
        // resume is ignored until the pause settles
        playback.resume(now);
        assert!(matches!(playback.state(), State::Pausing { .. }));

        let reported = silenced(now, now.head + 960);
        let silence_head = reported.silence.from_head.unwrap();
        playback.advance(Now {
            played: silence_head - 1_000,
            head: silence_head,
            silence: reported.silence,
        });
        assert_eq!(playback.state(), State::Paused);
        // pausing again while paused is a no-op
        let earlier = sink.silences;
        assert!(playback.pause(&mut sink, now));
        assert_eq!(sink.silences, earlier);
    }

    /// The whole transition table, one row at a time.
    #[test]
    fn conflicting_commands_never_stack_barriers() {
        let mut playback = playing(&[0, 48_000]);
        let mut now = start(&mut playback, 0, 1_000);
        let mut sink = FakeSink::default();

        // Playing → Pausing
        assert!(playback.pause(&mut sink, now));
        assert_eq!(sink.silences, 1);

        // stop during Pausing reuses the barrier instead of adding one
        assert!(playback.stop(&mut sink, now));
        assert_eq!(sink.silences, 1, "no second barrier");
        assert!(matches!(playback.state(), State::Stopping { .. }));

        // pause/seek during Stopping are no-ops
        assert!(playback.pause(&mut sink, now));
        assert!(
            !playback.seek(&mut sink, now, 10_000),
            "seek refused while stopping"
        );
        assert_eq!(sink.silences, 1);

        // the barrier lands and the transport stops
        let silence_head = now.head + 480;
        let reported = silenced(now, silence_head);
        now = Now {
            played: silence_head,
            head: silence_head,
            silence: reported.silence,
        };
        playback.advance(now);
        assert_eq!(playback.state(), State::Stopped);

        // seek from Stopped must not start playback
        assert!(!playback.seek(&mut sink, now, 48_000));
        assert_eq!(playback.state(), State::Stopped);
        assert_eq!(sink.silences, 1, "no barrier was pushed either");
    }

    #[test]
    fn seek_during_a_pending_transition_is_refused() {
        let mut playback = playing(&[0, 48_000]);
        let now = start(&mut playback, 0, 1_000);
        let mut sink = FakeSink::default();

        assert!(playback.pause(&mut sink, now));
        assert!(
            !playback.seek(&mut sink, now, 24_000),
            "refused while pausing"
        );
        assert_eq!(sink.silences, 1, "still one barrier");
        assert!(matches!(playback.state(), State::Pausing { .. }));
    }

    #[test]
    fn pause_during_seeking_does_not_stack_barriers() {
        let mut playback = playing(&[0, 48_000, 96_000]);
        let now = start(&mut playback, 0, 1_000);
        let mut sink = FakeSink::default();

        assert!(playback.seek(&mut sink, now, 48_000));
        assert_eq!(sink.silences, 1);
        assert!(
            playback.pause(&mut sink, now),
            "pause is a no-op while seeking"
        );
        assert_eq!(sink.silences, 1, "no second barrier");
        assert!(matches!(playback.state(), State::Seeking { .. }));

        // the seek settles into playing at its target
        let silence_head = now.head + 960;
        playback.advance(Now {
            played: silence_head,
            head: silence_head,
            silence: Silence {
                count: 1,
                from_head: Some(silence_head),
            },
        });
        assert_eq!(playback.state(), State::Playing);
        assert_eq!(playback.next_event_frame(), Some(48_000));
    }

    #[test]
    fn a_second_seek_is_refused_until_the_first_settles() {
        let mut playback = playing(&[0, 48_000, 96_000]);
        let now = start(&mut playback, 0, 1_000);
        let mut sink = FakeSink::default();

        assert!(playback.seek(&mut sink, now, 48_000));
        assert!(
            !playback.seek(&mut sink, now, 96_000),
            "refused while seeking"
        );
        assert_eq!(sink.silences, 1);
        assert!(matches!(
            playback.state(),
            State::Seeking { target: 48_000, .. }
        ));
    }

    #[test]
    fn seek_from_paused_stays_paused_at_the_new_position() {
        let mut playback = playing(&[0, 48_000, 96_000]);
        let now = start(&mut playback, 0, 1_000);
        let mut sink = FakeSink::default();

        // pause and settle
        assert!(playback.pause(&mut sink, now));
        let silence_head = now.head + 480;
        let reported = silenced(now, silence_head);
        playback.advance(Now {
            played: silence_head,
            head: silence_head,
            silence: reported.silence,
        });
        assert_eq!(playback.state(), State::Paused);

        // seek while paused: the transport must not start playing on its own
        assert!(playback.seek(&mut sink, now, 96_000));
        assert_eq!(sink.silences, 2, "the seek needs its own barrier");
        assert!(matches!(
            playback.state(),
            State::SeekingPaused { target: 96_000, .. }
        ));

        let second = silenced(reported, silence_head + 480);
        playback.advance(Now {
            played: silence_head + 480,
            head: silence_head + 480,
            silence: second.silence,
        });
        assert_eq!(playback.state(), State::Paused);
        assert_eq!(
            playback.next_event_frame(),
            Some(96_000),
            "the paused position moved to the seek target"
        );
        assert!(sink.sent.is_empty(), "nothing is queued while paused");

        // and resume plays from there
        playback.resume(now);
        assert_eq!(playback.state(), State::Playing);
    }

    #[test]
    fn stop_waits_for_the_tail_then_rewinds() {
        let mut playback = playing(&[0, 48_000]);
        let now = start(&mut playback, 0, 1_000);
        let mut sink = FakeSink::default();
        playback.pump(&mut sink, now);

        assert!(playback.stop(&mut sink, now));
        assert!(matches!(playback.state(), State::Stopping { .. }));
        playback.pump(&mut sink, now);
        assert!(sink.sent.is_empty(), "nothing is queued while stopping");

        let reported = silenced(now, now.head + 480);
        let silence_head = reported.silence.from_head.unwrap();
        playback.advance(Now {
            played: silence_head,
            head: silence_head,
            silence: reported.silence,
        });
        assert_eq!(playback.state(), State::Stopped);
        assert_eq!(playback.stats().remaining, 2, "the schedule was rewound");
        assert_eq!(playback.poll(now), None, "stopped queues nothing");
    }

    #[test]
    fn seek_waits_for_the_tail_so_old_and_new_audio_never_overlap() {
        let mut playback = playing(&[0, 48_000, 96_000]);
        let now = start(&mut playback, 0, 1_000);
        let mut sink = FakeSink::default();

        assert!(playback.seek(&mut sink, now, 48_000));
        assert_eq!(sink.silences, 1);
        assert!(matches!(playback.state(), State::Seeking { .. }));
        playback.pump(&mut sink, now);
        assert!(
            sink.sent.is_empty(),
            "no new events before the tail is done"
        );

        let reported = silenced(now, now.head + 960);
        let silence_played = reported.head - 1_000;
        playback.advance(Now {
            played: silence_played,
            head: reported.silence.from_head.unwrap(),
            silence: reported.silence,
        });
        assert_eq!(playback.state(), State::Playing);
        assert_eq!(
            playback.stats().remaining,
            2,
            "the first event is behind us"
        );

        let due_at = played_when_due(&playback, now, 48_000);
        let at = Now::new(
            due_at.max(silence_played),
            due_at.max(silence_played) + 1_000,
        );
        let due = playback.poll(at).expect("the event at the target is due");
        assert_eq!(due.sound_id, 48_000);
        assert!(
            due.at_frame >= reported.silence.from_head.unwrap(),
            "the new audio starts after the old one is silent"
        );
        playback.commit(due);
        assert_eq!(playback.stats().queued, 1);
    }

    #[test]
    fn a_burst_of_simultaneous_events_is_queued_in_one_tick() {
        let mut playback = playing(&[2_000; 8]);
        let now = start(&mut playback, 20_000, 2_000);
        let due_at = played_when_due(&playback, now, 2_000);
        let at = Now::new(due_at, due_at + 2_000);
        let mut sink = FakeSink::default();
        playback.pump(&mut sink, at);

        assert_eq!(sink.sent.len(), 8, "every simultaneous event is queued");
        assert!(sink.sent.iter().all(|(f, _)| *f == sink.sent[0].0));
        assert_eq!(playback.stats().queued, 8);
        assert_eq!(playback.stats().lost, 0);
        assert_eq!(playback.stats().remaining, 0);
    }

    #[test]
    fn nothing_is_queued_before_start() {
        let mut playback = playing(&[0]);
        let now = Now::new(0, 0);
        let mut sink = FakeSink::default();
        playback.pump(&mut sink, now);
        assert!(sink.sent.is_empty());
        assert_eq!(playback.state(), State::Stopped);
        assert_eq!(LOOKAHEAD_FRAMES_MS, 100);
    }
}
