//! Frame timing and statistics.

use std::time::Instant;

/// first N ms are ignored: presentation-path init and GPU clock transitions
/// would skew the stats
pub const WARMUP_MS: u64 = 2000;

/// Frame-interval histogram: 50 us buckets up to 6.4 ms, then one overflow
/// bucket. Coarser than the old exact sort, and free of both the allocation
/// and the sort.
pub const HIST_STEP_US: u32 = 50;
pub const HIST_BUCKETS: usize = 128;

/// Fixed-size bucket array: `[u32; 128]` has no `Default`, and this struct does
/// not want an allocation on the frame path either.
struct Hist([u32; HIST_BUCKETS]);

impl Default for Hist {
    fn default() -> Self {
        Self([0; HIST_BUCKETS])
    }
}

#[derive(Default)]
pub struct FrameStats {
    pub t_wait: u128,
    pub t_acq: u128,
    pub t_rec: u128,
    pub t_submit: u128,
    pub t_present: u128,
    /// thread CPU time spent inside the present call: wall time alone cannot
    /// tell "the driver burns a core" from "the thread waits on the flip queue"
    pub t_present_cpu: u128,
    pub t_events: u128,
    /// `Ui::draw` (text + panels geometry)
    pub t_ui: u128,
    /// test scene draw
    pub t_scene: u128,
    pub acq_calls: u32,
    pub acq_retries: u32,
    /// frames dropped from the timing because the gap was a second or more:
    /// a debugger pause or a sleep is not a frame and must not enter avg/max
    pub stalls: u64,
    /// present went through DWM composition instead of exclusive flip
    pub flip_lost: bool,
    /// hysteresis: consecutive windows below / above the flip threshold —
    /// present time fluctuates around 80 us under load, so the state may
    /// only change after several consistent windows
    flip_below_streak: u32,
    flip_above_streak: u32,
    /// frame intervals bucketed at `HIST_STEP_US`: the report used to clone
    /// and sort the whole window (allocation plus a sort of ~30k entries) on
    /// the frame thread, which is a stutter of its own
    hist: Hist,
    /// the same bucketing for the per-frame fence wait: its 95th/99th percentile
    /// is what tells a GPU-bound frame from a CPU-bound one
    wait_hist: Hist,
    /// intervals at or past the last bucket
    hist_overflow: u32,
    t_frame: Option<Instant>,
    pub window_start: u64,
    frames_in_window: u64,
    /// frames measured since start: the denominator of the violation share
    pub frames_total: u64,
    /// windows thrown away because a scene was activated in them: chart load
    /// and audio start are not frame cost, and measuring them made the
    /// offscreen contract report stalls the loop never had
    pub windows_discarded: u64,
    /// off-frame jobs that had to run inline because the queue was full
    pub inline_jobs: u64,
    /// the worst single sample of each stage in the window: an average hides
    /// the spike that the eye sees as a stutter
    pub max_wait: u128,
    pub max_acq: u128,
    pub max_rec: u128,
    pub max_ui: u128,
    pub max_scene: u128,
    pub max_submit: u128,
    pub max_present: u128,
    pub max_events: u128,
    pub max_gap: u128,

    /// over-budget frames whose time went into the gaps outside every stage
    pub over_gap: u32,
    /// over-budget frames by the stage that dominated one, indexed like
    /// `StageIndex`. This is the *dominant* stage of a frame; a frame whose
    /// interval is spread across stages without any of them dominating lands in
    /// [`over_other`](Self::over_other) instead, so the two are counted
    /// separately on purpose.
    pub over_by_stage: [u32; 8],
    /// intervals longer than one 240 Hz frame (4167 us) / longer than 1 ms
    pub over_1000: u32,
    pub over_4167: u32,
    /// of the over-budget frames: how many were the driver's present call
    /// taking at least half the interval, and how many were our own code.
    /// Counted per frame here, where the numbers exist, instead of being
    /// guessed from per-window maxima afterwards.
    pub over_present: u32,
    /// the frame waited on the image fence: the GPU had not finished
    pub over_wait: u32,
    /// over budget, but present, fence wait and gap together did not reach
    /// half the interval: the time is spread over our own stages
    pub over_other: u32,
    /// the last frame's present and fence-wait calls, to classify the interval
    /// they are part of
    last_present_ns: u128,
    last_wait_ns: u128,

    /// stage time accumulated inside the current frame: the interval minus it
    /// is the time spent outside every measured stage
    frame_stage_ns: u128,
    /// per-stage time of the current frame, for the dominant-stage split
    last_stage_ns: [u128; 8],
    /// longest interval in the window, gaps included (a stall is a stall even
    /// when it is long enough to be dropped from the averages)
    pub max_interval_us: u32,
    /// time the report itself (log write included) took, in ns: the frame
    /// interval covers it, so an unexplained stall may simply be the log
    pub max_log: u128,
    /// scene tick and the 120 Hz update step: both run in the frame head,
    /// outside every stage timer, and a stall there is still ours
    pub max_tick: u128,
    pub max_update: u128,
}

/// Position of a recorded stage in `over_by_stage`; the gap stages have no slot.
fn stage_index(stage: Stage) -> Option<usize> {
    Some(match stage {
        Stage::Wait => 0,
        Stage::Acq => 1,
        Stage::Rec => 2,
        Stage::Ui => 3,
        Stage::Scene => 4,
        Stage::Submit => 5,
        Stage::Present => 6,
        Stage::Events => 7,
    })
}

/// Which stage a sample belongs to.
#[derive(Clone, Copy)]
pub enum Stage {
    Wait,
    Acq,
    Rec,
    Ui,
    Scene,
    Submit,
    Present,
    Events,
}

impl FrameStats {
    /// Add one stage sample, keeping the window's worst case alongside the sum.
    pub fn stage(&mut self, stage: Stage, ns: u128) {
        // Head and Idle are handled before this split: they have maxima only
        let (sum, max) = match stage {
            Stage::Wait => (&mut self.t_wait, &mut self.max_wait),
            Stage::Acq => (&mut self.t_acq, &mut self.max_acq),
            Stage::Rec => (&mut self.t_rec, &mut self.max_rec),
            Stage::Ui => (&mut self.t_ui, &mut self.max_ui),
            Stage::Scene => (&mut self.t_scene, &mut self.max_scene),
            Stage::Submit => (&mut self.t_submit, &mut self.max_submit),
            Stage::Present => (&mut self.t_present, &mut self.max_present),
            Stage::Events => (&mut self.t_events, &mut self.max_events),
        };
        *sum += ns;
        *max = (*max).max(ns);
        self.frame_stage_ns += ns;
        if let Some(idx) = stage_index(stage) {
            self.last_stage_ns[idx] = ns;
        }
        match stage {
            Stage::Present => self.last_present_ns = ns,
            Stage::Wait => self.last_wait_ns = ns,
            _ => {}
        }
    }

    pub fn new(now_ms: u64) -> Self {
        Self {
            t_frame: Some(Instant::now()),
            window_start: now_ms,
            ..Default::default()
        }
    }

    /// Throw the current window away and start a fresh one: called when a
    /// scene is activated or left, so the window that carries the activation
    /// never reaches the report.
    pub fn discard_window(&mut self, now_ms: u64) {
        self.reset_window();
        self.window_start = now_ms;
        self.windows_discarded += 1;
    }

    /// end of frame: measure the full turn
    pub fn end_frame(&mut self) {
        if let Some(t) = self.t_frame.take() {
            let us = t.elapsed().as_micros().min(u32::MAX as u128) as u32;
            // take the per-frame numbers before anything resets them: reading
            // them after the reset is how every over-budget frame ended up
            // classified as "gap"
            let stage_us = self.frame_stage_ns / 1000;
            let present_us = self.last_present_ns / 1000;
            let wait_us = self.last_wait_ns / 1000;
            self.frame_stage_ns = 0;
            self.last_present_ns = 0;
            self.last_wait_ns = 0;
            self.last_stage_ns = [0; 8];

            self.max_interval_us = self.max_interval_us.max(us);
            // what the interval has that no stage accounts for
            let gap_us = (us as u128).saturating_sub(stage_us);
            let wb = (wait_us.min(u32::MAX as u128) as u32 / HIST_STEP_US) as usize;
            if wb < HIST_BUCKETS {
                self.wait_hist.0[wb] += 1;
            }
            self.max_gap = self.max_gap.max(gap_us);

            if us >= 1_000_000 {
                self.stalls += 1;
            } else {
                if us >= 1_000 {
                    self.over_1000 += 1;
                }
                if us > 4_167 {
                    self.over_4167 += 1;
                    let half = us as u128 / 2;
                    if present_us >= half {
                        self.over_present += 1;
                    } else if wait_us >= half {
                        self.over_wait += 1;
                    } else if gap_us >= half {
                        // the time went into the loop's own gaps, not a stage
                        self.over_gap += 1;
                    } else {
                        self.over_other += 1;
                    }
                    let (mut best, mut best_ns) = (0usize, 0u128);
                    for (i, &v) in self.last_stage_ns.iter().enumerate() {
                        if v > best_ns {
                            best = i;
                            best_ns = v;
                        }
                    }
                    self.over_by_stage[best] += 1;
                }
                let bucket = (us / HIST_STEP_US) as usize;
                if bucket < HIST_BUCKETS {
                    self.hist.0[bucket] += 1;
                } else {
                    self.hist_overflow += 1;
                }
            }
        }
        self.t_frame = Some(Instant::now());
        self.frames_in_window += 1;
        self.frames_total += 1;
    }

    /// Print stats for a `window_ms` window; returns (fps, ms/frame).
    pub fn report(&mut self, window_ms: u64) -> (i64, f64) {
        let frames = self.frames_in_window;
        let n = frames.max(1) as f64;
        let fps = (frames as f64 * 1000.0 / window_ms.max(1) as f64) as i64;
        // percentile from the histogram: walk the buckets instead of sorting
        let total: u32 = self.hist.0.iter().sum::<u32>() + self.hist_overflow;
        let pct = |p: f64| -> u32 {
            if total == 0 {
                return 0;
            }
            let want = ((total as f64 * p) as u32).min(total - 1);
            let mut seen = 0u32;
            for (i, &c) in self.hist.0.iter().enumerate() {
                seen += c;
                if seen > want {
                    return (i as u32 + 1) * HIST_STEP_US;
                }
            }
            HIST_BUCKETS as u32 * HIST_STEP_US
        };
        // 1%/0.1% lows: interval of the worst 1%/0.1% of frames, in ms
        let low = |frac: f64| -> f64 {
            if total == 0 {
                return 0.0;
            }
            let k = ((total as f64 * frac).ceil() as u32).max(1);
            let mut seen = 0u32;
            if self.hist_overflow >= k {
                return HIST_BUCKETS as f64 * HIST_STEP_US as f64 / 1000.0;
            }
            for (i, &c) in self.hist.0.iter().enumerate().rev() {
                seen += c;
                if seen >= k {
                    return ((i as u32 + 1) * HIST_STEP_US) as f64 / 1000.0;
                }
            }
            0.0
        };
        // fence-wait percentiles: the offscreen contract reads p95 against the
        // frame budget, and a max alone cannot separate a steady cost from spikes
        let wait_total: u32 = self.wait_hist.0.iter().sum();
        let wait_pct = |p: f64| -> u32 {
            if wait_total == 0 {
                return 0;
            }
            let want = ((wait_total as f64 * p) as u32).min(wait_total - 1);
            let mut seen = 0u32;
            for (i, &c) in self.wait_hist.0.iter().enumerate() {
                seen += c;
                if seen > want {
                    return (i as u32 + 1) * HIST_STEP_US;
                }
            }
            HIST_BUCKETS as u32 * HIST_STEP_US
        };
        let avg_us = {
            let mut sum = 0.0f64;
            for (i, &c) in self.hist.0.iter().enumerate() {
                sum += c as f64 * ((i as u32) as f64 + 0.5) * HIST_STEP_US as f64;
            }
            sum += self.hist_overflow as f64 * (HIST_BUCKETS as f64 * HIST_STEP_US as f64);
            sum / total.max(1) as f64
        };

        // presentation-path detector: on exclusive flip present costs
        // ~110-130 us CPU; consistently < 80 us means frames go through DWM
        // composition (flip lost: overlay/occlusion/HDR/driver settings).
        // Composition ALSO caps fps at ~3k on this machine — a low present
        // time with high fps means the flip path simply got faster (e.g.
        // NVML clock lock), not that flip was lost. So LOST requires BOTH:
        // low present time AND the composition fps ceiling. Hysteresis: 3
        // consecutive windows are required to change the state.
        let present_us = self.t_present as f64 / n / 1000.0;
        const FLIP_LOST_AFTER: u32 = 3;
        const FLIP_OK_AFTER: u32 = 3;
        const COMPOSITION_FPS_CEILING: i64 = 4500;
        // a target that never presents (offscreen rendering for CI) has no
        // flip path at all: present_us == 0 means "not applicable", not "fast"
        let offscreen = self.t_present == 0;
        if offscreen {
            self.flip_lost = false;
            self.flip_below_streak = 0;
            self.flip_above_streak = 0;
        } else if present_us < 80.0 && fps > 1000 && fps < COMPOSITION_FPS_CEILING {
            self.flip_below_streak += 1;
            self.flip_above_streak = 0;
            if self.flip_below_streak >= FLIP_LOST_AFTER {
                self.flip_lost = true;
            }
        } else if self.t_present > 0 {
            self.flip_above_streak += 1;
            self.flip_below_streak = 0;
            if self.flip_above_streak >= FLIP_OK_AFTER {
                self.flip_lost = false;
            }
        }
        let flip_note = if self.flip_lost {
            "  << !! FLIP LOST: present via DWM composition >>"
        } else {
            ""
        };

        crate::elog!(
            "fps: {fps} | cpu avg us/frame: wait {:.1} acq {:.1} rec {:.1} ui {:.1} scene {:.1} submit {:.1} present {:.1} events {:.1} | frame us avg {:.0} p95 {} max {} | 1% low {:.2} ms 0.1% low {:.2} ms | acq calls {} retries {} stalls {} | present cpu {:.1} us | max us: wait {} acq {} rec {} ui {} scene {} submit {} present {} events {} | interval max {} us | over 1ms {} over 4167us {} (present {} wait {} gap {} other {}) over by stage w{} a{} r{} u{} s{} b{} p{} e{} | log {} tick {} update {} gap {} us | wait p95 {} p99 {} us | windows discarded {} inline jobs {} frames {}{flip_note}",
            self.t_wait as f64 / n / 1000.0,
            self.t_acq as f64 / n / 1000.0,
            self.t_rec as f64 / n / 1000.0,
            self.t_ui as f64 / n / 1000.0,
            self.t_scene as f64 / n / 1000.0,
            self.t_submit as f64 / n / 1000.0,
            self.t_present as f64 / n / 1000.0,
            self.t_events as f64 / n / 1000.0,
            avg_us,
            pct(0.95),
            ((pct(0.99) as f64) * 1.0) as u32,
            low(0.01),
            low(0.001),
            self.acq_calls,
            self.acq_retries,
            self.stalls,
            self.t_present_cpu as f64 / n / 1000.0,
            self.max_wait / 1000,
            self.max_acq / 1000,
            self.max_rec / 1000,
            self.max_ui / 1000,
            self.max_scene / 1000,
            self.max_submit / 1000,
            self.max_present / 1000,
            self.max_events / 1000,
            self.max_interval_us,
            self.over_1000,
            self.over_4167,
            self.over_present,
            self.over_wait,
            self.over_gap,
            self.over_other,
            self.over_by_stage[0],
            self.over_by_stage[1],
            self.over_by_stage[2],
            self.over_by_stage[3],
            self.over_by_stage[4],
            self.over_by_stage[5],
            self.over_by_stage[6],
            self.over_by_stage[7],
            self.max_log / 1000,
            self.max_tick / 1000,
            self.max_update / 1000,
            self.max_gap / 1000,
            wait_pct(0.95),
            wait_pct(0.99),
            self.windows_discarded,
            self.inline_jobs,
            self.frames_total,
        );

        // a window with frames over budget gets a second line naming them: the
        // aggregated contract can only say "3 frames", this says which stage
        // and how long, so every violation has a name instead of a suspicion
        if self.over_4167 > 0 {
            crate::elog!(
                "<< OVER BUDGET >> {} frames in this window (present {} wait {} gap {} other {}) interval_max {} us, stage maxima: wait {} rec {} ui {} scene {} submit {} present {}",
                self.over_4167,
                self.over_present,
                self.over_wait,
                self.over_gap,
                self.over_other,
                self.max_interval_us / 1000,
                self.max_wait / 1000,
                self.max_rec / 1000,
                self.max_ui / 1000,
                self.max_scene / 1000,
                self.max_submit / 1000,
                self.max_present / 1000
            );
        }

        // a present spike is driver work, not ours, but if it starts to line up
        // with an action (scene switch, mode change, mouse) the marker makes the
        // correlation visible in the log next to the window it happened in
        if self.max_present > 2_000_000 {
            crate::elog!(
                "<< PRESENT SPIKE >> {} us in this window",
                self.max_present / 1000
            );
        }

        // one flush per window: the buffer keeps the syscall off every line,
        // and this keeps a killed run from losing the whole file
        crate::logging::flush_log();

        let ms = if fps > 0 { 1000.0 / fps as f64 } else { 0.0 };
        self.reset_window();
        (fps, ms)
    }

    pub fn reset_window(&mut self) {
        self.t_wait = 0;
        self.t_acq = 0;
        self.t_rec = 0;
        self.t_submit = 0;
        self.t_present = 0;
        self.t_present_cpu = 0;
        self.t_events = 0;
        self.t_ui = 0;
        self.t_scene = 0;
        self.acq_calls = 0;
        self.acq_retries = 0;
        self.hist = Hist::default();
        self.wait_hist = Hist::default();
        self.hist_overflow = 0;
        self.stalls = 0;
        self.max_wait = 0;
        self.max_acq = 0;
        self.max_rec = 0;
        self.max_ui = 0;
        self.max_scene = 0;
        self.max_submit = 0;
        self.max_present = 0;
        self.max_events = 0;
        self.over_1000 = 0;
        self.over_4167 = 0;
        self.over_present = 0;
        self.over_wait = 0;
        self.over_gap = 0;
        self.over_by_stage = [0; 8];
        self.max_gap = 0;

        self.over_other = 0;
        self.last_present_ns = 0;
        self.max_interval_us = 0;
        self.max_log = 0;
        self.max_tick = 0;
        self.max_update = 0;
        self.frames_in_window = 0;
    }
}
