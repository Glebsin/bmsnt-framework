//! Media tests: sample decoding, the PCM cache and BMS parsing/timing. All
//! synthetic — files are generated into a temp directory, so nothing here
//! depends on a real chart being installed.

mod decode {
    use crate::audio::decode::{decode_file, resolve};
    use crate::audio::render::write_wav_i16;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("bmsnt_media_{tag}"));
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    #[test]
    fn decodes_a_stereo_wav_to_stereo_f32() {
        let dir = temp_dir("decode_stereo");
        let path = dir.join("tone.wav");
        let frames = 960usize;
        let samples: Vec<f32> = (0..frames)
            .flat_map(|i| {
                let v = (i as f32 / frames as f32) * 2.0 - 1.0;
                [v, -v]
            })
            .collect();
        write_wav_i16(&path, 48_000, 2, &samples).expect("write wav");

        let pcm = decode_file(&path).expect("decode");
        assert_eq!(pcm.sample_rate, 48_000, "source rate is kept");
        assert_eq!(pcm.channels, 2);
        assert_eq!(pcm.frames(), frames, "frame count survives the round trip");
        // 16-bit quantisation only
        assert!((pcm.samples[0] + 1.0).abs() < 1e-2, "start of the ramp");
        // the ramp ends at 2*(frames-1)/frames - 1, not at exactly 1.0
        let expected_last = 2.0 * (frames - 1) as f32 / frames as f32 - 1.0;
        assert!(
            (pcm.samples[frames * 2 - 2] - expected_last).abs() < 1e-3,
            "end of it"
        );
        assert_eq!(pcm.samples[1], -pcm.samples[0], "channels stay separate");
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn mono_is_upmixed_to_stereo() {
        let dir = temp_dir("decode_mono");
        let path = dir.join("mono.wav");
        let samples: Vec<f32> = (0..480).map(|i| i as f32 / 480.0).collect();
        write_wav_i16(&path, 44_100, 1, &samples).expect("write wav");

        let pcm = decode_file(&path).expect("decode");
        assert_eq!(pcm.channels, 2, "the mixer only ever sees stereo");
        assert_eq!(pcm.sample_rate, 44_100);
        assert_eq!(pcm.frames(), 480);
        assert_eq!(pcm.samples[0], pcm.samples[1], "duplicated to both sides");
        std::fs::remove_file(&path).ok();
    }

    /// Compressed-format fixtures are **not** shipped with the crate: the repo
    /// carries no audio files at all. The five tests that need real containers
    /// are `#[ignore]`d and read `BMSNT_FIXTURES`, a directory holding
    /// `tone.ogg`, `tone22.ogg`, `tone.mp3` and `tone.flac` (0.25 s of 440 Hz
    /// mono, 44.1 kHz / 22.05 kHz). Everything else here is generated into
    /// `std::env::temp_dir()` and removed.
    fn fixture(name: &str) -> std::path::PathBuf {
        let dir = std::env::var("BMSNT_FIXTURES").expect(
            "set BMSNT_FIXTURES=<dir> with tone.ogg, tone22.ogg, tone.mp3 and tone.flac              - these tests need real containers and the repository ships none",
        );
        std::path::Path::new(&dir).join(name)
    }

    /// Fundamental of the decoded signal, from zero crossings of the left
    /// channel. Enough to prove the samples really are the 440 Hz tone and not
    /// just "some audio with a plausible length".
    fn fundamental_hz(pcm: &crate::audio::pcm::Pcm) -> f64 {
        let left: Vec<f32> = pcm
            .samples
            .as_chunks::<2>()
            .0
            .iter()
            .map(|f| f[0])
            .collect();
        let crossings = left
            .windows(2)
            .filter(|w| (w[0] <= 0.0) != (w[1] <= 0.0))
            .count();
        let seconds = left.len() as f64 / pcm.sample_rate as f64;
        crossings as f64 / 2.0 / seconds
    }

    fn assert_440_hz(pcm: &crate::audio::pcm::Pcm) {
        let hz = fundamental_hz(pcm);
        assert!(
            (hz - 440.0).abs() < 440.0 * 0.05,
            "fundamental {hz:.1} Hz is not the 440 Hz tone"
        );
    }

    fn assert_tone(pcm: &crate::audio::pcm::Pcm, expected_frames: usize, tolerance: usize) {
        assert_eq!(pcm.sample_rate, 44_100, "source rate is kept");
        assert_eq!(pcm.channels, 2, "mono source upmixed to stereo");
        let frames = pcm.frames();
        assert!(
            frames.abs_diff(expected_frames) <= tolerance,
            "{frames} frames, expected {expected_frames} ±{tolerance}"
        );
        let peak = pcm.samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        assert!(
            peak > 0.1,
            "tone should decode with real amplitude, peak {peak}"
        );
        assert!(
            peak <= 1.01,
            "a normalised tone stays inside full scale: {peak}"
        );
        assert_eq!(
            pcm.samples[0], pcm.samples[1],
            "both channels carry the mono signal"
        );
    }

    #[test]
    #[ignore = "needs BMSNT_FIXTURES=<dir with tone.ogg/tone22.ogg/tone.mp3/tone.flac> — a WINDOWS path, e.g. C:/music/fixtures"]
    fn decodes_ogg_vorbis() {
        let pcm = decode_file(&fixture("tone.ogg")).expect("decode ogg");
        // 0.25 s at 44.1 kHz
        assert_tone(&pcm, 11_025, 256);
        assert_440_hz(&pcm);
    }

    #[test]
    #[ignore = "needs BMSNT_FIXTURES=<dir with tone.ogg/tone22.ogg/tone.mp3/tone.flac> — a WINDOWS path, e.g. C:/music/fixtures"]
    fn decodes_mp3() {
        let pcm = decode_file(&fixture("tone.mp3")).expect("decode mp3");
        // the encoder's delay/padding shifts the frame count by a few hundred
        assert_tone(&pcm, 11_025, 2_000);
        assert_440_hz(&pcm);
    }

    #[test]
    #[ignore = "needs BMSNT_FIXTURES=<dir with tone.ogg/tone22.ogg/tone.mp3/tone.flac> — a WINDOWS path, e.g. C:/music/fixtures"]
    fn decodes_flac() {
        let pcm = decode_file(&fixture("tone.flac")).expect("decode flac");
        assert_tone(&pcm, 11_025, 16);
        assert_440_hz(&pcm);
    }

    /// A chained stream (two OGG streams concatenated) must be decoded in full.
    /// The reader reports a reset between them; treating that as end-of-file is
    /// what silently truncated files used to do.
    #[test]
    #[ignore = "needs BMSNT_FIXTURES=<dir with tone.ogg/tone22.ogg/tone.mp3/tone.flac> — a WINDOWS path, e.g. C:/music/fixtures"]
    fn a_chained_ogg_stream_is_decoded_completely() {
        let dir = temp_dir("chain");
        let path = dir.join("chained.ogg");
        let one = std::fs::read(fixture("tone.ogg")).expect("read asset");
        let mut both = one.clone();
        both.extend_from_slice(&one);
        std::fs::write(&path, &both).expect("write chained");

        let single = decode_file(&fixture("tone.ogg")).expect("decode single");
        let pcm = decode_file(&path).expect("decode chained");

        assert!(
            pcm.frames() >= single.frames() * 2 - 1024,
            "chained stream decoded {} frames, single is {}",
            pcm.frames(),
            single.frames()
        );
        assert!(
            pcm.frames() > single.frames() + single.frames() / 2,
            "the second stream must be present, not silently dropped"
        );
        std::fs::remove_file(&path).ok();
    }

    /// A chained stream whose second half uses another sample rate cannot be
    /// concatenated into one buffer: reporting it must be an explicit error,
    /// not audio that plays at the wrong pitch.
    #[test]
    #[ignore = "needs BMSNT_FIXTURES=<dir with tone.ogg/tone22.ogg/tone.mp3/tone.flac> — a WINDOWS path, e.g. C:/music/fixtures"]
    fn a_chained_stream_with_a_new_sample_rate_is_rejected() {
        let dir = temp_dir("chain_rate");
        let path = dir.join("mixed.ogg");

        let mut bytes = std::fs::read(fixture("tone.ogg")).expect("read 44.1 kHz asset");
        bytes.extend_from_slice(
            &std::fs::read(fixture("tone22.ogg")).expect("read 22.05 kHz asset"),
        );
        std::fs::write(&path, &bytes).expect("write mixed chain");

        let err = decode_file(&path).expect_err("a rate change must be refused");
        let message = format!("{err:#}");
        assert!(
            message.contains("sample rate"),
            "the error must name the problem, got: {message}"
        );
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn a_missing_file_is_an_error() {
        let dir = temp_dir("decode_missing");
        let err = decode_file(&dir.join("nope.wav")).expect_err("must fail");
        assert!(format!("{err:#}").contains("nope.wav"));
    }

    #[test]
    fn resolve_tries_the_bms_sample_extensions() {
        let dir = temp_dir("resolve");
        let wav = dir.join("s01.wav");
        write_wav_i16(&wav, 48_000, 2, &[0.0; 8]).expect("write wav");

        // name without extension, and with the wrong one
        assert_eq!(resolve(&dir, "s01").as_deref(), Some(wav.as_path()));
        assert_eq!(resolve(&dir, "s01.wav").as_deref(), Some(wav.as_path()));
        assert!(resolve(&dir, "s02").is_none());
        assert!(resolve(&dir, "").is_none());
        std::fs::remove_file(&wav).ok();
    }
}

mod cache {
    use crate::audio::cache::SoundCache;
    use crate::audio::pcm::PcmTable;
    use crate::audio::queue::Cmd;
    use crate::audio::render::write_wav_i16;
    use std::path::PathBuf;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("bmsnt_cache_{tag}"));
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    fn wav(dir: &std::path::Path, name: &str, value: f32) -> PathBuf {
        let path = dir.join(name);
        let samples: Vec<f32> = vec![value; 240 * 2];
        write_wav_i16(&path, 48_000, 2, &samples).expect("write wav");
        path
    }

    #[test]
    fn a_long_note_with_the_same_wav_on_both_ends_has_no_tail_sound() {
        // beatoraja stores a same-wav LN end as -2, silent in its driver; BMZ
        // normalizes it to `end_sound = None` (import/long_note.rs). A second
        // `Start` for the same id would stop the head's own voice.
        let chart = crate::bms::BmsChart::parse(
            "#BPM 120
#WAV01 a.wav
#00051:0101
",
        );
        assert_eq!(chart.held.len(), 1);
        assert_eq!(chart.held[0].start_sound, 1);
        assert_eq!(
            chart.held[0].end_sound, None,
            "same wav: the tail is silent"
        );
    }

    #[test]
    fn a_long_note_with_its_own_end_wav_keeps_the_tail_sound() {
        let chart = crate::bms::BmsChart::parse(
            "#BPM 120
#WAV01 a.wav
#WAV02 b.wav
#00051:0102
",
        );
        assert_eq!(chart.held.len(), 1);
        assert_eq!(chart.held[0].start_sound, 1);
        assert_eq!(chart.held[0].end_sound, Some(2), "a different wav sounds");
    }

    #[test]
    fn a_long_note_whose_end_names_no_existing_wav_sounds_once() {
        // the tail points at 05, and no `#WAV05` exists: the pair is kept, but
        // the schedule can open only the head, because there is no sample to
        // start at the tail
        use crate::bms::BmsSong;

        let dir = temp_dir("ln_missing_end");
        wav(&dir, "a.wav", 0.5);
        let path = dir.join("t.bms");
        std::fs::write(
            &path,
            "#BPM 120
#WAV01 a.wav
#00051:0105
",
        )
        .expect("write chart");

        let table = PcmTable::with_capacity(8);
        let song = BmsSong::load(&path, &table).expect("load");
        assert_eq!(song.chart.held.len(), 1, "the pair itself exists");
        assert_eq!(song.chart.held[0].end_sound, Some(5));
        let schedule = song.schedule_at(44_100);
        assert_eq!(schedule.len(), 1, "only the head has a sample to start");
        assert_eq!(schedule[0].at_frame, 0);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn the_chart_length_includes_a_trailing_long_note() {
        // the feeder parks the transport on `last_event_time`, so a tail that
        // ends after the last ordinary note must be what the length reports —
        // otherwise the chart parks before that tail is handed to the mixer
        let chart = crate::bms::BmsChart::parse(
            "#BPM 120
#00011:0101
#00051:0001
#00151:01
",
        );
        // last ordinary hit is at 1 s, the held tail is at 2 s
        assert!(
            (chart.last_event_time() - 2.0).abs() < 1e-9,
            "{}",
            chart.last_event_time()
        );

        // and a chart that is only long notes reports its tail as well
        let only_ln = crate::bms::BmsChart::parse(
            "#BPM 120
#00051:01
#00151:01
",
        );
        assert!(
            (only_ln.last_event_time() - 2.0).abs() < 1e-9,
            "{}",
            only_ln.last_event_time()
        );
    }

    #[test]
    fn both_ends_of_a_long_note_become_separate_starts() {
        // not just the parsed fields: the schedule itself must carry two starts,
        // each with its own wav, and no `until` slice — the tail is a new voice,
        // which is what LR2's JudgeManager and BMZ's LongEnd scheduling do
        use crate::bms::BmsSong;

        let dir = temp_dir("ln_schedule");
        wav(&dir, "a.wav", 0.5);
        wav(&dir, "b.wav", -0.5);
        let path = dir.join("t.bms");
        std::fs::write(
            &path,
            "#BPM 120
#WAV01 a.wav
#WAV02 b.wav
#00051:0102
",
        )
        .expect("write chart");

        let table = PcmTable::with_capacity(8);
        let song = BmsSong::load(&path, &table).expect("load");
        let schedule = song.schedule_at(44_100);

        assert_eq!(schedule.len(), 2, "head and tail are two starts");
        assert_eq!(schedule[0].at_frame, 0);
        assert_eq!(schedule[1].at_frame, 44_100, "the tail lands one second in");
        assert!(schedule[0].until.is_none(), "no slice on the head");
        assert!(schedule[1].until.is_none(), "no slice on the tail");
        let ids: Vec<u64> = schedule
            .iter()
            .filter_map(|s| match &s.cmd {
                Cmd::Start(start) => Some(start.sound_id),
                _ => None,
            })
            .collect();
        assert_eq!(ids, vec![1, 2], "each end keeps its own #WAVxx");
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn the_same_key_decodes_once_and_takes_one_slot() {
        let dir = temp_dir("once");
        let path = wav(&dir, "a.wav", 0.5);
        let table = PcmTable::with_capacity(8);
        let mut cache = SoundCache::new();

        let first = cache.load(&table, "01", &path).expect("load");
        let second = cache.load(&table, "01", &path).expect("cached");
        assert_eq!(first, second, "the same key must reuse the slot");
        assert_eq!(cache.len(), 1);
        assert_eq!(table.len(), 1, "only one PCM slot was published");
        assert_eq!(cache.get("01").expect("hit").pcm.frames(), 240);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn different_keys_take_different_slots() {
        let dir = temp_dir("keys");
        let a = wav(&dir, "a.wav", 0.25);
        let b = wav(&dir, "b.wav", -0.25);
        let table = PcmTable::with_capacity(8);
        let mut cache = SoundCache::new();

        let ra = cache.load(&table, "01", &a).expect("load a");
        let rb = cache.load(&table, "02", &b).expect("load b");
        assert_ne!(ra, rb);
        assert_eq!(table.len(), 2);
        assert!(table.get(ra).expect("a readable").samples[0] > 0.0);
        assert!(table.get(rb).expect("b readable").samples[0] < 0.0);
        std::fs::remove_file(&a).ok();
        std::fs::remove_file(&b).ok();
    }

    #[test]
    fn load_all_reports_missing_files_without_aborting() {
        let dir = temp_dir("report");
        let present = wav(&dir, "here.wav", 0.1);
        let table = PcmTable::with_capacity(8);
        let mut cache = SoundCache::new();

        let report = cache.load_all(
            &table,
            &dir,
            vec![
                ("01".to_string(), "here".to_string()),
                ("02".to_string(), "gone".to_string()),
            ],
        );
        assert_eq!(report.loaded, 1);
        assert_eq!(report.missing, vec!["gone".to_string()]);
        assert!(report.failed.is_empty());
        assert!(!report.is_clean());

        // loading the same list again is a no-op, not a second slot
        let again = cache.load_all(&table, &dir, vec![("01".to_string(), "here".to_string())]);
        assert_eq!(again.loaded, 0);
        assert_eq!(table.len(), 1);
        std::fs::remove_file(&present).ok();
    }
}

mod bms {
    use crate::bms::BmsChart;

    #[test]
    fn parses_metadata_and_the_wav_table() {
        let chart = BmsChart::parse(
            "#PLAYER 1\n\
             #TITLE Sample Song\n\
             #ARTIST Someone\n\
             #GENRE Techno\n\
             #BPM 150\n\
             #WAV01 kick.wav\n\
             #WAV0A snare.ogg\n",
        );
        assert_eq!(chart.title, "Sample Song");
        assert_eq!(chart.artist, "Someone");
        assert_eq!(chart.genre, "Techno");
        assert_eq!(chart.bpm, 150.0);
        assert_eq!(chart.sounds.get(&1).map(String::as_str), Some("kick.wav"));
        assert_eq!(chart.sounds.get(&10).map(String::as_str), Some("snare.ogg"));
        assert!(chart.events.is_empty());
    }

    #[test]
    fn base_62_charts_read_ids_in_base_62() {
        // `#BASE 62` is the whole difference for a chart like [Another7].bme:
        // `10` is 62, not 36, and `0G` is 16 in both bases, so a chart only
        // breaks above 35 sounds — which is most of them
        let chart = BmsChart::parse(
            "#BASE 62
             #BPM 150
             #WAV0G snare.wav
             #WAV10 crash.wav
             #00011:0G10
",
        );
        assert!(chart.base62, "the header declares base 62");
        assert_eq!(
            chart.sounds.get(&16).map(String::as_str),
            Some("snare.wav"),
            "0G is 16"
        );
        assert_eq!(
            chart.sounds.get(&62).map(String::as_str),
            Some("crash.wav"),
            "10 is 62 in base 62"
        );
        let sounds: Vec<u32> = chart.events.iter().map(|e| e.sound).collect();
        assert_eq!(sounds, vec![16, 62], "the objects decode the same way");
        // and the key the loader looks up is the one the file wrote
        let keys: Vec<String> = crate::bms::BmsChart::sound_files(&chart)
            .map(|(k, _)| k)
            .collect();
        assert!(keys.contains(&"0G".to_string()));
        assert!(keys.contains(&"10".to_string()));
    }

    #[test]
    fn base_36_charts_keep_their_own_key_text() {
        // without `#BASE 62` the same `10` is 36, and the key stays `10` — the
        // lookup used to format ids as hex, which made every chart above 35
        // keysounds play the wrong sample
        let chart = BmsChart::parse(
            "#BPM 150
#WAV10 crash.wav
#00011:10
",
        );
        assert!(!chart.base62);
        assert_eq!(chart.sounds.get(&36).map(String::as_str), Some("crash.wav"));
        assert_eq!(chart.events[0].sound, 36);
        let keys: Vec<String> = crate::bms::BmsChart::sound_files(&chart)
            .map(|(k, _)| k)
            .collect();
        assert_eq!(keys, vec!["10".to_string()]);
    }

    #[test]
    fn four_beats_of_a_120_bpm_measure_are_two_seconds() {
        let chart = BmsChart::parse("#BPM 120\n#WAV01 a\n#00011:01010101\n");
        let times: Vec<f64> = chart.events.iter().map(|e| e.time).collect();
        assert_eq!(times.len(), 4);
        for (got, want) in times.iter().zip([0.0, 0.5, 1.0, 1.5]) {
            assert!((got - want).abs() < 1e-9, "got {got}, want {want}");
        }
        assert_eq!(chart.measures, 1);
    }

    #[test]
    fn a_half_length_measure_halves_its_duration() {
        // measure 1 is 2 beats instead of 4
        let chart =
            BmsChart::parse("#BPM 120\n#WAV01 a\n#00011:01010101\n#00102:0.5\n#00111:0101\n");
        let measure_one: Vec<f64> = chart
            .events
            .iter()
            .filter(|e| e.measure == 1)
            .map(|e| e.time)
            .collect();
        assert_eq!(measure_one.len(), 2);
        // measure 0 ends at 2.0 s; the half measure lasts 1 s
        assert!((measure_one[0] - 2.0).abs() < 1e-9, "{measure_one:?}");
        assert!((measure_one[1] - 2.5).abs() < 1e-9, "{measure_one:?}");
    }

    #[test]
    fn an_inline_bpm_change_speeds_up_the_rest_of_the_measure() {
        // 240 BPM from the middle of measure 0
        let chart = BmsChart::parse("#BPM 120\n#WAV01 a\n#00003:00F0\n#00011:01010101\n");
        let times: Vec<f64> = chart.events.iter().map(|e| e.time).collect();
        assert_eq!(chart.bpm_changes, 1);
        for (got, want) in times.iter().zip([0.0, 0.5, 1.0, 1.25]) {
            assert!((got - want).abs() < 1e-9, "got {got}, want {want}");
        }
    }

    #[test]
    fn bgm_and_lanes_both_produce_events_in_order() {
        let chart = BmsChart::parse("#BPM 120\n#WAV01 a\n#WAV02 b\n#00001:02\n#00011:01000000\n");
        assert_eq!(chart.events.len(), 2);
        assert_eq!(chart.events[0].measure, 0);
        // both start at position 0, BGM (channel 01) sorts before the lane
        assert_eq!(chart.events[0].channel, 0x01);
        assert_eq!(chart.events[0].sound, 2);
        assert_eq!(chart.events[1].channel, 0x11);
        assert_eq!(chart.events[1].sound, 1);
        assert!(chart.events.iter().all(|e| e.time == 0.0));
    }

    #[test]
    fn rests_and_malformed_pairs_are_skipped() {
        let chart = BmsChart::parse("#BPM 120\n#WAV01 a\n#00011:00000100\n#00012:**\n");
        assert_eq!(chart.events.len(), 1, "only the real hit survives");
        assert_eq!(chart.events[0].sound, 1);
        assert!((chart.events[0].position - 0.5).abs() < 1e-9);
    }

    #[test]
    fn hidden_lane_channels_are_parsed_but_never_scheduled() {
        // 31-39 / 41-49 are hidden lanes. beatoraja preloads their samples
        // (`AbstractAudioDriver` walks `TimeLine.getHiddenNote`) but its play
        // loop schedules only `TimeLine.getNote` (`BMSPlayer`), so a chart that
        // mirrors its visible notes into the hidden lanes must not sound every
        // note twice. [Another7].bme in the audit chart is exactly such a chart:
        // scheduling the hidden lanes put an extra 1133 notes on top of the
        // 2566 the reference plays.
        let chart = BmsChart::parse(
            "#BPM 120
#WAV01 a
#00031:01
#00041:01
#00011:01
",
        );
        assert_eq!(chart.events.len(), 1, "only the visible note is scheduled");
        assert_eq!(chart.events[0].channel, 0x11);
        assert_eq!(chart.hidden.len(), 2, "both hidden hits are kept");
        // lanes come out of a `HashMap`, so the two are compared as a set
        let mut lanes: Vec<u8> = chart.hidden.iter().map(|e| e.channel).collect();
        lanes.sort_unstable();
        assert_eq!(lanes, vec![0x31, 0x41]);
        assert!(chart.hidden.iter().all(|e| e.time == 0.0));
    }

    #[test]
    fn a_long_note_pair_keeps_the_wav_of_each_end() {
        // both ends sound, each with the wav its own object names: LR2's
        // JudgeManager replays the keysound at the tail and play0 restarts it,
        // so the two ends are independent samples, not one sliced voice
        let chart = BmsChart::parse(
            "#BPM 120
#WAV01 a.wav
#WAV02 b.wav
#00051:0102
#00061:0304
",
        );
        assert_eq!(chart.held.len(), 2, "one held note per channel");
        // lanes come out of a `HashMap`, so the pairs are compared as a set
        let mut pairs: Vec<(u32, Option<u32>)> = chart
            .held
            .iter()
            .map(|span| (span.start_sound, span.end_sound))
            .collect();
        pairs.sort_unstable();
        assert_eq!(pairs, vec![(1, Some(2)), (3, Some(4))]);
        assert!(
            chart.held.iter().all(|span| span.end > span.start),
            "the tail lands after the head"
        );
        assert!(
            chart.events.is_empty(),
            "long-note hits are not one-shot events"
        );
    }

    #[test]
    fn a_chart_with_only_long_notes_still_walks_its_measures() {
        // no ordinary channels at all: the measure range must come from the
        // long-note data, or the whole chart would be ignored
        let chart = BmsChart::parse("#BPM 120\n#WAV01 a\n#00251:01000100\n");
        assert_eq!(chart.measures, 3, "measure 2 is part of the chart");
        assert_eq!(chart.events.len(), 0);
        assert_eq!(chart.long_notes.len(), 2, "both entries carry a time");
        // measure 2 starts at 4.0 s at 120 BPM (two 4-beat measures before it)
        assert!(
            (chart.long_notes[0].time - 4.0).abs() < 1e-9,
            "{:?}",
            chart.long_notes[0]
        );
        // the second entry sits at position 0.5 of the same measure
        assert!(
            (chart.long_notes[1].time - 5.0).abs() < 1e-9,
            "{:?}",
            chart.long_notes[1]
        );
    }

    #[test]
    fn long_note_channels_are_not_scheduled_as_one_shots() {
        // channel 51 is a long-note lane: two entries bracket a held note
        let chart =
            BmsChart::parse("#BPM 120\n#WAV01 a\n#WAV02 b\n#00051:01000100\n#00011:01000000\n");
        assert_eq!(
            chart.events.len(),
            1,
            "only the ordinary channel produces a keysound event"
        );
        assert_eq!(chart.events[0].channel, 0x11);
        assert_eq!(chart.long_notes.len(), 2, "both long-note entries are kept");
        assert!(chart.long_notes.iter().all(|n| n.channel == 0x51));
        assert_eq!(
            chart.long_notes.iter().map(|n| n.sound).collect::<Vec<_>>(),
            vec![1, 1]
        );
        assert!(
            chart.events.iter().all(|e| e.channel != 0x51),
            "a long note must never become a Start"
        );
    }

    #[test]
    fn a_note_without_a_wav_definition_produces_no_event() {
        // `#WAV01` is missing, so the middle hit has nothing to start
        let chart = BmsChart::parse(
            "#BPM 120
#WAV02 a
#00011:02010202
",
        );
        assert_eq!(chart.events.len(), 3);
        assert!(chart.events.iter().all(|e| e.sound == 2));
    }

    #[test]
    fn a_stop_pauses_the_timeline_at_its_position() {
        // #STOP01 48 = one full beat at the current tempo (1/192 measure units, so 48 per beat)
        let chart =
            BmsChart::parse("#BPM 120\n#WAV01 a\n#STOP01 48\n#00009:0001\n#00011:01010101\n");
        assert_eq!(chart.applied_stops, 1);
        let times: Vec<f64> = chart.events.iter().map(|e| e.time).collect();
        // positions 0, .25, .5, .75 of a 2 s measure; the stop sits at .5 and
        // lasts one beat = 0.5 s, so the note at .5 sounds before the pause
        assert!((times[0] - 0.0).abs() < 1e-9, "{times:?}");
        assert!((times[1] - 0.5).abs() < 1e-9, "{times:?}");
        assert!(
            (times[2] - 1.0).abs() < 1e-9,
            "note on the stop position: {times:?}"
        );
        // 1.5 s of normal time plus the 0.5 s pause
        assert!(
            (times[3] - 2.0).abs() < 1e-9,
            "the pause shifts everything after: {times:?}"
        );
    }

    #[test]
    fn every_stop_in_a_measure_shifts_the_notes_after_it() {
        // two 1-beat stops: at position 0 and at 0.5
        let chart = BmsChart::parse(
            "#BPM 120
#WAV01 a
#STOP01 48
#00009:01000100
#00011:01010101
",
        );
        assert_eq!(chart.applied_stops, 2);
        let times: Vec<f64> = chart.events.iter().map(|e| e.time).collect();
        for (got, want) in times.iter().zip([0.0, 1.0, 1.5, 2.5]) {
            assert!(
                (got - want).abs() < 1e-9,
                "got {got}, want {want} in {times:?}"
            );
        }
    }

    #[test]
    fn a_stop_at_the_end_of_a_measure_delays_the_next_measure() {
        // the 8th pair of channel 09 is the stop, i.e. position 7/8 of measure 0
        let chart = BmsChart::parse(
            "#BPM 120
#WAV01 a
#STOP01 48
#00009:0000000000000001
#00011:00000001
#00111:01000000
",
        );
        let in_measure_zero: Vec<f64> = chart
            .events
            .iter()
            .filter(|e| e.measure == 0)
            .map(|e| e.time)
            .collect();
        let in_measure_one: Vec<f64> = chart
            .events
            .iter()
            .filter(|e| e.measure == 1)
            .map(|e| e.time)
            .collect();
        // the note at position 6/8 = 1.5 s comes before the stop
        assert!(
            (in_measure_zero[0] - 1.5).abs() < 1e-9,
            "{in_measure_zero:?}"
        );
        // the next measure starts at 2.0 s plus the 0.5 s pause
        assert!((in_measure_one[0] - 2.5).abs() < 1e-9, "{in_measure_one:?}");
    }

    #[test]
    fn a_stop_before_a_tempo_change_uses_the_new_tempo_for_the_pause() {
        // 240 BPM from position 0.5 and a 1-beat stop at the same position, so
        // the pause is 60/240 = 0.25 s
        let chart = BmsChart::parse(
            "#BPM 120
#WAV01 a
#STOP01 48
#00009:0001
#00003:00F0
#00011:01010101
",
        );
        let times: Vec<f64> = chart.events.iter().map(|e| e.time).collect();
        for (got, want) in times.iter().zip([0.0, 0.5, 1.0, 1.5]) {
            assert!(
                (got - want).abs() < 1e-9,
                "got {got}, want {want} in {times:?}"
            );
        }
    }

    #[test]
    fn a_referenced_bpm_change_is_applied() {
        // channel 08 references #BPM01, which is 240
        let chart =
            BmsChart::parse("#BPM 120\n#BPM01 240\n#WAV01 a\n#00008:0001\n#00011:01010101\n");
        assert_eq!(chart.applied_bpm_refs, 1);
        let times: Vec<f64> = chart.events.iter().map(|e| e.time).collect();
        for (got, want) in times.iter().zip([0.0, 0.5, 1.0, 1.25]) {
            assert!((got - want).abs() < 1e-9, "got {got}, want {want}");
        }
    }

    #[test]
    fn named_bpm_and_stop_definitions_are_parsed_even_without_references() {
        // definitions on their own change nothing: no channel points at them
        let chart = BmsChart::parse("#BPM 120\n#BPM01 200\n#STOP01 48\n");
        assert_eq!(chart.bpm_table.get(&1), Some(&200.0));
        assert_eq!(chart.stop_table.get(&1), Some(&48));
        assert_eq!(chart.applied_bpm_refs, 0, "no channel 08 uses #BPM01");
        assert_eq!(chart.applied_stops, 0, "no channel 09 uses #STOP01");
        // `bpm_changes` counts inline channel-03 changes, and there are none
        assert_eq!(chart.bpm_changes, 0);
    }

    /// Trailing inaudible noise must not extend the chart: an Ogg Vorbis sample
    /// can keep a dither floor for seconds after its music stops.
    #[test]
    fn trailing_noise_does_not_extend_the_chart() {
        use crate::audio::pcm::PcmTable;
        use crate::bms::BmsSong;

        let dir = std::env::temp_dir().join("bmsnt_trailing_noise");
        std::fs::create_dir_all(&dir).expect("temp dir");
        let rate = 48_000usize;
        let frames = rate * 2;
        let mut wav_bytes = Vec::with_capacity(44 + frames * 4);
        wav_bytes.extend_from_slice(b"RIFF");
        wav_bytes.extend_from_slice(&(36u32 + frames as u32 * 4).to_le_bytes());
        wav_bytes.extend_from_slice(b"WAVEfmt ");
        wav_bytes.extend_from_slice(&16u32.to_le_bytes());
        wav_bytes.extend_from_slice(&1u16.to_le_bytes());
        wav_bytes.extend_from_slice(&2u16.to_le_bytes());
        wav_bytes.extend_from_slice(&(rate as u32).to_le_bytes());
        wav_bytes.extend_from_slice(&(rate as u32 * 4).to_le_bytes());
        wav_bytes.extend_from_slice(&4u16.to_le_bytes());
        wav_bytes.extend_from_slice(&16u16.to_le_bytes());
        wav_bytes.extend_from_slice(b"data");
        wav_bytes.extend_from_slice(&(frames as u32 * 4).to_le_bytes());
        // half a second of music, then one and a half seconds of one-LSB dither
        for frame in 0..frames {
            let value: i16 = if frame < rate / 2 {
                8000
            } else if frame % 2 == 0 {
                1
            } else {
                -1
            };
            for _ in 0..2 {
                wav_bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        std::fs::write(dir.join("a.wav"), &wav_bytes).expect("wav");
        let path = dir.join("t.bms");
        std::fs::write(
            &path,
            "#BPM 120
#WAV01 a.wav
#00011:01
",
        )
        .expect("write chart");

        let table = PcmTable::with_capacity(8);
        let song = BmsSong::load(&path, &table).expect("load");
        let end = song.audio_end_time();
        assert!(
            (end - 0.55).abs() < 0.1,
            "the chart must end with the music, not with the noise, got {end}"
        );
        std::fs::remove_file(&path).ok();
    }

    /// The progress bar and the transport run to the end of the last sample, not to
    /// the last note: a backing track starting under the final note keeps playing
    /// after it, and the bar must not stop early.
    #[test]
    fn the_chart_length_includes_the_tail_of_the_last_sample() {
        use crate::audio::pcm::PcmTable;
        use crate::bms::BmsSong;

        let dir = std::env::temp_dir().join("bmsnt_audio_end_tail");
        std::fs::create_dir_all(&dir).expect("temp dir");
        // 3 s of 16-bit stereo silence is enough: only its length matters
        let frames = 48_000 * 3;
        let mut wav_bytes = Vec::with_capacity(44 + frames * 4);
        wav_bytes.extend_from_slice(b"RIFF");
        wav_bytes.extend_from_slice(&(36u32 + frames as u32 * 4).to_le_bytes());
        wav_bytes.extend_from_slice(b"WAVEfmt ");
        wav_bytes.extend_from_slice(&16u32.to_le_bytes());
        wav_bytes.extend_from_slice(&1u16.to_le_bytes());
        wav_bytes.extend_from_slice(&2u16.to_le_bytes());
        wav_bytes.extend_from_slice(&48_000u32.to_le_bytes());
        wav_bytes.extend_from_slice(&(48_000u32 * 4).to_le_bytes());
        wav_bytes.extend_from_slice(&4u16.to_le_bytes());
        wav_bytes.extend_from_slice(&16u16.to_le_bytes());
        wav_bytes.extend_from_slice(b"data");
        wav_bytes.extend_from_slice(&(frames as u32 * 4).to_le_bytes());
        // a quiet but audible tone for the whole 3 s: -44 dBFS, above the
        // -60 dBFS floor `audible_frames` uses
        wav_bytes.resize(44 + frames * 4, 0);
        for frame in 0..frames {
            let at = 44 + frame * 4;
            wav_bytes[at..at + 2].copy_from_slice(&200i16.to_le_bytes());
            wav_bytes[at + 2..at + 4].copy_from_slice(&200i16.to_le_bytes());
        }
        std::fs::write(dir.join("a.wav"), &wav_bytes).expect("wav");
        let path = dir.join("t.bms");
        std::fs::write(
            &path,
            "#BPM 120
#WAV01 a.wav
#00111:01
",
        )
        .expect("write chart");

        let table = PcmTable::with_capacity(8);
        let song = BmsSong::load(&path, &table).expect("load");
        // the note sits at 2 s (measure 1 at 120 BPM) and the sample lasts 3 s
        assert!(
            (song.chart.last_event_time() - 2.0).abs() < 1e-9,
            "{}",
            song.chart.last_event_time()
        );
        let end = song.audio_end_time();
        assert!(
            (end - 5.0).abs() < 0.02,
            "the sample tail must extend the chart length, got {end}"
        );
        std::fs::remove_file(&path).ok();
    }
}
