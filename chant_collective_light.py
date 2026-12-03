"""
chant_collective_light.py - the light-sensor version. Two photoresistors on an
Arduino Nano 33 IoT (see chant_light/chant_light.ino), or keys 1 2 3 4 on the keyboard.
The screen shows both sensors' live readings, the threshold, and the last
message received from the Arduino, to help set things up.

  cover A0 = start recording, uncover = stop + play back
  cover A1 = add to collective
  cover both = play collective, uncover either = stop

Keyboard (same as chant_collective.py):

  tap 1  record / stop  - plays sound_effects/start when recording begins; when you stop, your voice plays back and sinks on its own:
                          words clear, lowering toward 136.1 Hz, fading into a drone.
                          Recording again discards the previous one unless it was added.
  tap 2  add to collective - saves your recording (a .wav in the collective/ folder)
                          and plays sound_effects/success.
                          Only the newest 4 are kept; older ones are deleted.
  tap 3  play collective - all 4 saved recordings start together and sink at the
                          same pace; one voice at a time is in the spotlight (loud)
                          while the others murmur underneath, drifting between
                          voices; as they reach the chant, all become equally loud.
  tap 4  stop           - stop all sound, instantly
  knob on A0           - volume (keyboard: - and =)
  hold 2 (2 s)         - remove my recording from the collective (only the one
                          added in this session, so nobody else's can be erased);
                          plays sound_effects/crumple when it's gone

  ESC quit
"""
import json
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd
import pygame
from scipy.io import wavfile
from scipy.signal import lfilter

SR = 44100
BLOCK = 2048
RAMP_SECONDS = 20        # each voice's descent to full depth
MELT_START = 0.5         # where words start fading into the drone
TARGET_HZ = 136.1        # every chant lands on this note
COLLECTIVE_SIZE = 4      # how many saved voices play together
LAYER_LEVEL = 0.6        # voices already holding, while a new one is speaking
COLLECTIVE_RAMP_SECONDS = 30   # play collective: how long all voices take to reach the chant
SPOT_SECONDS = (3.0, 5.0)      # play collective: how long one voice stays in the spotlight
BACKGROUND_LEVEL = 0.15        # play collective: volume of the voices not in the spotlight
COLLECTIVE_DIR = Path(__file__).resolve().parent / "collective"
SFX_DIR = Path(__file__).resolve().parent / "sound_effects"
STATS_FILE = Path(__file__).resolve().parent / "recording_stats.json"
HOLD_SECONDS = 2.0       # keyboard hold length (the Arduino has its own HOLD_MS)
SERIAL_PORT = None       # None = find the Arduino automatically; or e.g. "COM5" / "/dev/ttyACM0"


# ---------------------------------------------------------------- DSP blocks

class DelayLine:
    """Ring-buffer delay. Processes in chunks no longer than the delay so the
    feedback math stays vectorized (every 'past' sample already exists)."""

    def __init__(self, delay):
        self.d = int(delay)
        self.buf = np.zeros(self.d)
        self.pos = 0

    def process(self, x, step):
        # step(chunk, past) -> (output_chunk, value_to_store)
        out = np.empty_like(x)
        i = 0
        while i < len(x):
            m = min(self.d, len(x) - i)
            idx = (self.pos + np.arange(m)) % self.d
            y, store = step(x[i:i + m], self.buf[idx])
            self.buf[idx] = store
            out[i:i + m] = y
            self.pos = (self.pos + m) % self.d
            i += m
        return out


class OnePoleLowPass:
    def __init__(self):
        self.zi = np.zeros(1)

    def process(self, x, cutoff):
        a = np.exp(-2 * np.pi * cutoff / SR)
        y, self.zi = lfilter([1 - a], [1, -a], x, zi=self.zi)
        return y


class Reverb:
    """Small Schroeder/Freeverb-style reverb: parallel combs -> series allpasses."""
    COMBS = [1116, 1188, 1277, 1356, 1422, 1491]
    ALLPASSES = [556, 441, 341, 225]

    def __init__(self, room=0.84):
        self.room = room
        self.combs = [DelayLine(d) for d in self.COMBS]
        self.aps = [DelayLine(d) for d in self.ALLPASSES]
        self.tone = OnePoleLowPass()
        self.damp = [np.zeros(1) for _ in self.COMBS]

    def process(self, x):
        g = self.room
        x = self.tone.process(x, 4000)  # darker input = less metallic ring
        a = np.exp(-2 * np.pi * 2000 / SR)  # highs lose energy every echo, like a real room
        acc = np.zeros_like(x)
        for ci, c in enumerate(self.combs):
            def step(s, past, ci=ci):
                fb, self.damp[ci] = lfilter([1 - a], [1, -a], past, zi=self.damp[ci])
                y = s + g * fb
                return y, y
            acc += c.process(x, step)
        acc /= len(self.combs)

        def allpass(s, p):
            v = s + 0.5 * p
            return -0.5 * v + p, v

        for ap in self.aps:
            acc = ap.process(acc, allpass)
        return acc


class Resonator:
    """Damped feedback comb (Karplus-Strong style): rings like a low string/bowl
    at freq and its harmonics. Tuned to the recorded voice."""

    def __init__(self, freq):
        self.line = DelayLine(SR / freq)
        self.zi = np.zeros(1)

    def process(self, x, g, damp=2500):
        a = np.exp(-2 * np.pi * damp / SR)

        def step(s, past):
            fb, self.zi = lfilter([1 - a], [1, -a], past, zi=self.zi)
            y = s + g * fb
            return y, y

        return self.line.process(x, step)


class PitchShifter:
    """Phase vocoder: lowers the pitch but keeps the words at normal speed,
    so speech stays understandable."""

    N = 4096

    def __init__(self):
        self.H = self.N // 4
        self.win = np.hanning(self.N)
        self.k = np.arange(self.N // 2 + 1)
        self.omega = 2 * np.pi * self.k / self.N
        self.phase = np.zeros(len(self.k))
        self.acc = np.zeros(self.N)
        self.ready = np.zeros(0)
        self.head = 0

    def _frame(self, src, ratio):
        n, H = len(src), self.H
        idx = (self.head + np.arange(self.N)) % n
        a = np.fft.rfft(src[idx] * self.win)
        b = np.fft.rfft(src[(idx + H) % n] * self.win)
        # exact frequency in each bin, from how far its phase moved over H samples
        dphi = np.angle(b) - np.angle(a) - self.omega * H
        dphi = (dphi + np.pi) % (2 * np.pi) - np.pi
        freq = self.omega + dphi / H
        # move everything down by 'ratio'
        srcbin = self.k / ratio
        j = np.minimum(np.round(srcbin).astype(int), len(self.k) - 1)
        mag = np.interp(srcbin, self.k, np.abs(b), right=0)
        # phase locking: each spectral peak advances smoothly; the bins around it
        # keep their original shape relative to it (keeps the sound full, not phasey)
        peaks = np.nonzero((mag[1:-1] > mag[:-2]) & (mag[1:-1] >= mag[2:]))[0] + 1
        if len(peaks) == 0:
            peaks = np.array([0])
        peak_phase = self.phase[peaks] + freq[j[peaks]] * ratio * H
        owner = np.searchsorted((peaks[:-1] + peaks[1:]) / 2, self.k)
        ang = np.angle(b)
        self.phase = (peak_phase[owner] + ang[j] - ang[j[peaks[owner]]]) % (2 * np.pi)
        self.acc += np.fft.irfft(mag * np.exp(1j * self.phase), self.N) * self.win
        out = self.acc[:H].copy()
        self.acc = np.concatenate([self.acc[H:], np.zeros(H)])
        self.head = (self.head + H) % n
        return out / 1.5

    def process(self, src, frames, ratio):
        while len(self.ready) < frames:
            self.ready = np.concatenate([self.ready, self._frame(src, ratio)])
        out, self.ready = self.ready[:frames], self.ready[frames:]
        return out


class Stretch:
    """Paulstretch-style smear: big overlapping windows of the loop with their
    phases scrambled. Speech melts into a sustained, choir-like drone. As 'deep'
    rises the read head crawls (1 s of speech -> ~20 s), consecutive windows
    blend into each other, and the whole thing is shifted to the target pitch."""

    N = 16384  # ~0.37 s windows

    def __init__(self):
        self.hop = self.N // 4
        self.win = np.hanning(self.N)
        self.head = 0.0
        self.acc = np.zeros(self.N)  # overlap-add buffer
        self.ready = np.zeros(0)
        self.prev = None
        f = np.fft.rfftfreq(self.N, 1 / SR)
        self.tilt = 1 / (1 + (f / 1800) ** 4)  # steep roll-off of the hiss above ~1.8 kHz

    def _frame(self, src, deep, ratio, rng):
        n = len(src)
        idx = (int(self.head) + np.arange(self.N)) % n
        mag = np.abs(np.fft.rfft(src[idx] * self.win))
        if self.prev is not None:  # blur over time
            a = 0.7 * deep
            mag = a * self.prev + (1 - a) * mag
        self.prev = mag
        k = np.arange(len(mag))
        mag = np.interp(k / ratio, k, mag, right=0) * self.tilt  # pitch shift, minus hiss
        phase = rng.uniform(0, 2 * np.pi, len(mag))
        self.acc += np.fft.irfft(mag * np.exp(1j * phase), self.N) * self.win
        out = self.acc[:self.hop].copy()
        self.acc = np.concatenate([self.acc[self.hop:], np.zeros(self.hop)])
        self.head = (self.head + self.hop * (1 - 0.95 * deep)) % n
        return out / 1.5

    def process(self, src, frames, deep, ratio, rng):
        while len(self.ready) < frames:
            self.ready = np.concatenate([self.ready, self._frame(src, deep, ratio, rng)])
        out, self.ready = self.ready[:frames], self.ready[frames:]
        return out


def detect_pitch(x):
    """Rough average speaking pitch via autocorrelation of loud frames."""
    size, f0s = 2048, []
    lo, hi = int(SR / 400), int(SR / 60)
    for s0 in range(0, len(x) - size, size // 2):
        fr = x[s0:s0 + size]
        if np.sqrt(np.mean(fr ** 2)) < 0.05:
            continue
        fr = fr - fr.mean()
        ac = np.fft.irfft(np.abs(np.fft.rfft(fr, 2 * size)) ** 2)[:size]
        lag = lo + int(np.argmax(ac[lo:hi]))
        if ac[lag] > 0.4 * ac[0]:
            f0s.append(SR / lag)
    return float(np.median(f0s)) if f0s else 130.0


def note_name(f):
    m = int(round(69 + 12 * np.log2(f / 440)))
    return ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"][m % 12] + str(m // 12 - 1)


# ---------------------------------------------------------------- one voice's journey

def prepare_loop(chunks):
    """Raw mic chunks -> normalized, silence-trimmed, click-free loop (or None)."""
    loop = np.concatenate(chunks).astype(np.float64) if chunks else np.zeros(0)
    if len(loop) < SR * 0.2:
        return None
    peak = np.abs(loop).max()
    if peak > 1e-3:
        loop *= 0.8 / peak
    win = int(0.01 * SR)
    env = np.sqrt(np.convolve(loop ** 2, np.ones(win) / win, mode="same"))
    loud = np.nonzero(env > 0.03)[0]
    if len(loud):
        pad = int(0.02 * SR)
        loop = loop[max(0, loud[0] - pad):loud[-1] + pad]
    if len(loop) < SR * 0.2:
        return None
    fade = int(0.005 * SR)
    ramp = np.linspace(0, 1, fade)
    loop[:fade] *= ramp
    loop[-fade:] *= ramp[::-1]
    return loop


class Track:
    """One recording going through the descent on its own clock: clear words,
    lowering toward 136.1 Hz, fading into its drone, then holding there.
    Keeps its own hum, tuned to its owner's voice."""

    def __init__(self, loop, start_delay=0.0, ramp=None):
        self.loop = loop
        self.ramp = ramp or RAMP_SECONDS
        self.f0 = detect_pitch(loop)
        target = TARGET_HZ if self.f0 >= TARGET_HZ else TARGET_HZ / 2  # always go down
        self.target_ratio = target / self.f0
        self.voice = PitchShifter()
        self.cloud = Stretch()
        self.drone_on = False
        self.res = Resonator(self.f0 / 2)
        self.res_lp = OnePoleLowPass()
        self.lp1 = OnePoleLowPass()
        self.lp2 = OnePoleLowPass()
        self.t = -int(start_delay * SR)  # samples since this track began (negative = waiting)
        self.gain = None
        self.src = None         # file it came from (collective playback)
        self.removed = False    # fading out because its owner removed it
        self.spot_w = 0.0       # play collective: how much it's in the spotlight (0..1)
        self.weave_g = 0.0

    @property
    def deep(self):
        return float(np.clip(self.t / (self.ramp * SR), 0, 1))

    @property
    def started(self):
        return self.t >= 0

    def process(self, frames, rng):
        """Returns (signal, reverb_send), or None if this track hasn't begun yet."""
        if self.t < 0:
            self.t += frames
            return None
        deep = self.deep
        self.t += frames
        ratio = self.target_ratio ** deep

        u = float(np.clip((deep - MELT_START) / (1 - MELT_START), 0, 1))
        melt = u * u * (3 - 2 * u)  # smooth S-curve
        voice = self.voice.process(self.loop, frames, ratio) if melt < 1 else np.zeros(frames)
        if melt > 0:
            if not self.drone_on:  # start smearing from where the words are
                self.cloud.head = float(self.voice.head)
                self.drone_on = True
            drone = self.cloud.process(self.loop, frames, melt, ratio, rng)
            drone = self.lp2.process(self.lp1.process(drone, 2200), 2200)
        else:
            drone = np.zeros(frames)
        mix = voice * np.cos(melt * np.pi / 2) + 1.5 * drone * np.sin(melt * np.pi / 2)
        ring = self.res.process(self.res_lp.process(mix, 700), 0.88 * deep, damp=900) * 0.1 * deep
        return mix + ring, 0.15 + 0.5 * melt


# ---------------------------------------------------------------- the collective (saved on disk)

class Collective:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(exist_ok=True)

    def files(self):
        return sorted(self.folder.glob("*.wav"))  # names are timestamps -> oldest first

    def newest(self):
        """The (up to) COLLECTIVE_SIZE most recent recordings, oldest first, as (path, loop)."""
        loops = []
        for f in self.files()[-COLLECTIVE_SIZE:]:
            sr, data = wavfile.read(f)
            if sr != SR:
                continue
            loops.append((f, data.astype(np.float64) / 32768.0))
        return loops

    def count(self):
        return min(len(self.files()), COLLECTIVE_SIZE)

    def add(self, loop):
        name = datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".wav"
        path = self.folder / name
        wavfile.write(path, SR, (np.clip(loop, -1, 1) * 32767).astype(np.int16))
        for old in self.files()[:-COLLECTIVE_SIZE]:  # beyond the newest 4: deleted for good
            old.unlink(missing_ok=True)
        return path

    def remove(self, path):
        path = Path(path)
        if path.exists():
            path.unlink()
            return True
        return False


# ---------------------------------------------------------------- stats (numbers only, no audio)

class Stats:
    """Keeps running totals of recording lengths in recording_stats.json:
    every recording made, and those added to the collective. Survives restarts
    and deletions; only counts and seconds are stored."""

    def __init__(self, path=STATS_FILE):
        self.path = Path(path)
        self.data = {"made": {"count": 0, "seconds": 0.0}, "added": {"count": 0, "seconds": 0.0}}
        try:
            self.data.update(json.loads(self.path.read_text()))
        except (FileNotFoundError, ValueError):
            pass

    def log(self, kind, seconds):
        d = self.data[kind]
        d["count"] += 1
        d["seconds"] += float(seconds)
        d["average_seconds"] = d["seconds"] / d["count"]
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2))
        tmp.replace(self.path)  # never leaves a half-written file


# ---------------------------------------------------------------- sound effects

def load_effect(name):
    """Load sound_effects/<name>.<any extension> (mp3, wav, ogg) as stereo float at SR."""
    files = sorted(SFX_DIR.glob(name + ".*"))
    if not files:
        print(f"note: no sound_effects/{name} file found - skipping that sound")
        return None
    arr = None
    for f in files:  # try each (e.g. start.wav when start.m4a can't be read)
        try:
            pygame.mixer.init(frequency=SR, size=-16, channels=2)  # only used to decode the file
            freq = pygame.mixer.get_init()[0]
            arr = pygame.sndarray.array(pygame.mixer.Sound(str(f))).astype(np.float64) / 32768.0
            pygame.mixer.quit()
            break
        except Exception:
            pygame.mixer.quit()
    if arr is None:
        print(f"note: couldn't load sound_effects/{name} (use .wav, .mp3 or .ogg) - skipping that sound")
        return None
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    if freq != SR:
        from scipy.signal import resample_poly
        arr = resample_poly(arr, SR, freq, axis=0)
    return arr[:, :2]


# ---------------------------------------------------------------- engine

class Engine:
    """States: idle | recording | mine (your recording playing) | collective"""

    def __init__(self, collective, stats=None):
        self.collective = collective
        self.stats = stats if stats is not None else Stats()
        self.state = "idle"
        self.chunks = []
        self.current = None        # your latest recording (raw loop)
        self.current_saved = False
        self.current_file = None   # where it was saved, so its owner can remove it
        self.tracks = []
        self.master = 1.0          # fades to 0 on a stop
        self.spotlight = None      # play collective: the voice currently heard clearly
        self.spot_left = 0.0
        self.crumple = load_effect("crumple")
        self.success = load_effect("success")
        self.start = load_effect("start")
        self.error = load_effect("error")
        self.sfx, self.sfx_pos = None, 0  # effect currently playing
        self.volume = 1.0       # 0..1 from the knob
        self._vol_now = 1.0     # what's applied (glides to avoid clicks)
        self.reverb = Reverb()
        self.rng = np.random.default_rng()
        self.level = 0.0
        self.lock = threading.Lock()
        self.in_stream = self.out_stream = None

    # --- streams (opened once, left running)
    def open_streams(self):
        names = [d["name"] for d in sd.query_devices()]
        dev = "pulse" if "pulse" in names else None
        self.in_stream = sd.InputStream(device=dev, samplerate=SR, channels=1, blocksize=BLOCK,
                                        latency="high", callback=self._in_cb)
        self.out_stream = sd.OutputStream(device=dev, samplerate=SR, channels=2, blocksize=BLOCK,
                                          latency="high", callback=self._out_cb)
        self.in_stream.start()
        self.out_stream.start()

    def close(self):
        for s in (self.in_stream, self.out_stream):
            if s is not None:
                s.stop()
                s.close()

    # --- the three buttons; each returns a short message for the screen
    def press_record(self):
        if self.state == "recording":
            raw_peak = max((float(np.abs(c).max()) for c in self.chunks), default=0.0)
            loop = prepare_loop(self.chunks) if raw_peak >= 1e-3 else None
            with self.lock:
                if raw_peak < 1e-3:
                    self.state = "idle"
                    print("WARNING: the microphone recorded pure silence. Check Windows Settings -> "
                          "Privacy & security -> Microphone (allow desktop apps).")
                    return "mic is silent - check Windows microphone permission"
                if loop is None:
                    self.state = "idle"
                    return "too short - try again"
                self.current, self.current_saved, self.current_file = loop, False, None
                self.stats.log("made", len(loop) / SR)
                self.tracks = [Track(loop)]
                self.master = 1.0
                self.state = "mine"
            return "listen... press 2 to add it to the collective"
        with self.lock:
            lost = self.current is not None and not self.current_saved
            self.current, self.current_saved, self.current_file = None, False, None
            self.tracks = []
            self.master = 1.0
            self.chunks = []
            self.state = "recording"
            if self.start is not None:
                self.sfx, self.sfx_pos = self.start, 0
        return "previous recording discarded" if lost else ""

    def press_add(self):
        if self.state == "recording":
            return "finish recording first"
        if self.current is None:
            if self.error is not None:
                self.sfx, self.sfx_pos = self.error, 0
            return "nothing to add yet - record first"
        if self.current_saved:
            return "already in the collective"
        self.current_file = self.collective.add(self.current)
        self.current_saved = True
        self.stats.log("added", len(self.current) / SR)
        if self.success is not None:
            self.sfx, self.sfx_pos = self.success, 0
        return "added to the collective"

    def press_stop(self):
        """Hold 1 or 3: silence everything at once. A recording in progress is discarded."""
        with self.lock:
            was = self.state
            self.chunks = []
            self.tracks = []
            self.state = "idle"
            self.master = 1.0
            self.sfx = None           # cut any sound effect too
            self.reverb = Reverb()    # no reverb tail left ringing
        if was == "recording":
            return "recording cancelled"
        return "sound stopped" if was in ("mine", "collective", "stopping") else ""

    def press_remove(self):
        """Hold 2: take back the recording added in this session - and only that one."""
        if not (self.current_saved and self.current_file):
            return "nothing of yours in the collective to remove"
        self.collective.remove(self.current_file)
        with self.lock:
            for tr in self.tracks:  # if it's playing in the collective, fade it out
                if tr.src is not None and Path(tr.src) == Path(self.current_file):
                    tr.removed = True
        self.current_saved, self.current_file = False, None
        if self.crumple is not None:
            self.sfx, self.sfx_pos = self.crumple, 0
        return "your recording was removed from the collective"

    def press_play(self):
        if self.state == "recording":
            return "finish recording first"
        loops = self.collective.newest()
        if not loops:
            return "the collective is empty - record and press 2"
        # one after another: each starts when the previous reaches full depth
        tracks = []
        for i, (path, l) in enumerate(loops):
            tr = Track(l, ramp=COLLECTIVE_RAMP_SECONDS)  # all start together
            tr.src = path
            tracks.append(tr)
        with self.lock:
            self.tracks = tracks
            self.master = 1.0
            self.spotlight, self.spot_left = None, 0.0
            self.state = "collective"
        return ""

    # --- audio
    def _in_cb(self, indata, frames, time, status):
        if self.state == "recording":
            self.chunks.append(indata[:, 0].copy())
            self.level = float(np.abs(indata).max())

    def _out_cb(self, outdata, frames, time, status):
        with self.lock:
            # drop tracks that finished fading out after being removed
            self.tracks = [t for t in self.tracks if not (t.removed and t.gain is not None and t.gain < 1e-3)]
            tracks = list(self.tracks)
            state = self.state
        dry = np.zeros(frames)
        wet = np.zeros(frames)
        outs = [(tr, r) for tr in tracks if (r := tr.process(frames, self.rng)) is not None]
        if outs:
            kept = [tr for tr, _ in outs if not tr.removed] or [outs[-1][0]]
            newest = kept[-1]
            n = len(kept)
            if state == "collective":
                self._weave(kept, frames)
            for tr, (sig, send) in outs:
                if tr.removed:
                    g = 0.0
                elif state == "collective":
                    g = tr.weave_g
                elif newest.deep >= 1:                 # everyone has arrived: equal voices
                    g = 1.2 / np.sqrt(n)
                elif tr is newest:                   # the one currently speaking
                    g = 1.0
                else:                                # chants already holding underneath
                    g = LAYER_LEVEL / np.sqrt(n - 1)
                rate = 0.08 if tr.removed else (1.0 if state == "collective" else 0.02)
                tr.gain = g if tr.gain is None else tr.gain + rate * (g - tr.gain)
                dry += sig * tr.gain
                wet += sig * tr.gain * send
            self.reverb.room = 0.84 + 0.12 * max(tr.deep for tr, _ in outs)
        room = self.reverb.process(wet) * 0.6  # keeps ringing out after a stop
        if state == "stopping":  # ~2 s fade, then silence
            self.master *= 0.9
            if self.master < 1e-3:
                with self.lock:
                    self.tracks, self.state, self.master = [], "idle", 1.0
                self.reverb = Reverb()
                outdata.fill(0)
                self._mix_sfx(outdata)
                self._apply_volume(outdata)
                return
        outdata[:, 0] = np.tanh((dry * 0.707 + room) * self.master)
        outdata[:, 1] = np.tanh((dry * 0.707 + room) * self.master)
        self._mix_sfx(outdata)
        self._apply_volume(outdata)
        if self.state != "recording":
            self.level = float(np.abs(outdata).max())


    def _weave(self, kept, frames):
        """Play collective: drift the spotlight from voice to voice (random order,
        ~1 s crossfades); the others stay quietly underneath. As the voices melt
        into the chant, the spotlight dissolves until all are equally loud."""
        dt = frames / SR
        self.spot_left -= dt
        if self.spotlight not in kept or self.spot_left <= 0:
            choices = [t for t in kept if t is not self.spotlight] or kept
            self.spotlight = choices[int(self.rng.integers(len(choices)))]
            self.spot_left = float(self.rng.uniform(*SPOT_SECONDS))
        a = 1 - np.exp(-dt / 1.0)  # ~1 s crossfade
        u = float(np.clip((min(t.deep for t in kept) - MELT_START) / (1 - MELT_START), 0, 1))
        melt = u * u * (3 - 2 * u)
        equal = 1.2 / np.sqrt(len(kept))
        for t in kept:
            t.spot_w += a * ((1.0 if t is self.spotlight else 0.0) - t.spot_w)
            weave = BACKGROUND_LEVEL + (1 - BACKGROUND_LEVEL) * t.spot_w
            t.weave_g = (1 - melt) * weave + melt * equal

    def _mix_sfx(self, outdata):
        """Add the sound effect (if one is playing) on top, untouched by fades."""
        sfx = self.sfx
        if sfx is None:
            return
        chunk = sfx[self.sfx_pos:self.sfx_pos + len(outdata)]
        outdata[:len(chunk)] += chunk
        self.sfx_pos += len(chunk)
        if self.sfx_pos >= len(sfx):
            self.sfx = None

    def set_volume(self, percent):
        self.volume = float(np.clip(percent, 0, 100)) / 100

    def _apply_volume(self, outdata):
        """Master volume on everything the listener hears (squared = feels even across the knob)."""
        target = self.volume ** 2
        ramp = np.linspace(self._vol_now, target, len(outdata))[:, None]
        outdata *= ramp
        self._vol_now = target


# ---------------------------------------------------------------- Arduino (USB serial)

def serial_worker(events, status):
    """Background thread: finds the Arduino, reads REC / ADD / PLAY lines."""
    try:
        import serial
        from serial.tools import list_ports
    except ImportError:
        status["text"] = "pyserial not installed - keys 1-4 only"
        return

    def find_port():
        if SERIAL_PORT:
            return SERIAL_PORT
        for p in list_ports.comports():
            if p.vid == 0x2341 or "Arduino" in (p.description or "") or "ttyACM" in p.device:
                return p.device
        return None

    while True:
        port = find_port()
        if not port:
            status["text"] = "Arduino not found - keys 1-4 work"
            time.sleep(2)
            continue
        try:
            with serial.Serial(port, 115200, timeout=1) as ser:
                status["text"] = f"Arduino connected ({port})"
                while True:
                    line = ser.readline().decode(errors="ignore").strip()
                    if not line:
                        continue
                    status["heard_at"] = time.time()
                    if line.startswith("LEVELS "):
                        try:
                            status["levels"] = [int(x) for x in line.split()[1:4]]
                        except ValueError:
                            pass
                        continue
                    status["last"] = (line, time.time())
                    print("arduino:", line)
                    if line in ("REC", "RECSTART", "RECSTOP", "ADD", "PLAY", "STOP", "HOLD2") or line.startswith("VOL "):
                        events.put(line)
        except Exception as e:
            # e.g. "Access is denied" = the Arduino IDE's Serial Monitor is still open
            status["text"] = f"can't use {port}: {str(e)[:60]} - retrying"
            time.sleep(2)


# ---------------------------------------------------------------- screen

def main():
    pygame.init()
    W, H = 680, 790
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Chant Collective - light sensors")
    small = pygame.font.SysFont(None, 24)
    font = pygame.font.SysFont(None, 28)
    big = pygame.font.SysFont(None, 44)
    clock = pygame.time.Clock()

    engine = Engine(Collective(COLLECTIVE_DIR))
    engine.open_streams()
    events, serial_status = queue.Queue(), {"text": "looking for Arduino..."}
    threading.Thread(target=serial_worker, args=(events, serial_status), daemon=True).start()

    flash, flash_until = "", 0.0
    keymap = {pygame.K_1: 0, pygame.K_2: 1, pygame.K_3: 2, pygame.K_4: 3}
    taps, holds = ("REC", "ADD", "PLAY", "STOP"), (None, "HOLD2", None, None)  # only 2 has a hold
    key_down = {}  # button index -> [time pressed, hold already fired]
    actions = {"REC": engine.press_record, "ADD": engine.press_add, "PLAY": engine.press_play,
               "STOP": engine.press_stop, "HOLD2": engine.press_remove,
               # light sensors (chant_light.ino) say start/stop explicitly instead of toggling
               "RECSTART": lambda: engine.press_record() if engine.state != "recording" else "",
               "RECSTOP": lambda: engine.press_record() if engine.state == "recording" else ""}
    running = True
    while running:
        clock.tick(60)
        now = pygame.time.get_ticks() / 1000
        presses = []
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                running = False
            elif ev.type == pygame.KEYDOWN and ev.key in keymap:
                if holds[keymap[ev.key]] is None:
                    presses.append(taps[keymap[ev.key]])  # no hold on this key: act right away
                else:
                    key_down[keymap[ev.key]] = [now, False]
            elif ev.type == pygame.KEYUP and ev.key in keymap:
                held = key_down.pop(keymap[ev.key], None)
                if held and not held[1]:
                    presses.append(taps[keymap[ev.key]])  # released early: a tap
        for i, held in key_down.items():  # held long enough: a hold (fires once)
            if not held[1] and now - held[0] >= HOLD_SECONDS:
                held[1] = True
                presses.append(holds[i])
        while not events.empty():
            presses.append(events.get())
        keys = pygame.key.get_pressed()  # keyboard volume: hold - or =
        if keys[pygame.K_MINUS] or keys[pygame.K_EQUALS]:
            step = (keys[pygame.K_EQUALS] - keys[pygame.K_MINUS]) * 1.0
            engine.set_volume(engine.volume * 100 + step)
        for p in presses:
            if p.startswith("VOL "):
                try:
                    engine.set_volume(int(p.split()[1]))
                except ValueError:
                    pass
                continue
            msg = actions[p]()
            if msg:
                flash, flash_until = msg, now + 3.5

        # ---------- draw
        screen.fill((20, 20, 28))
        state = engine.state
        tracks = list(engine.tracks)

        title = {
            "idle": "press 1 to record",
            "recording": f"recording...  {sum(map(len, engine.chunks)) / SR:.1f}s",
            "mine": "your voice",
            "collective": "the collective",
            "stopping": "fading out",
        }[state]
        tc = (240, 90, 100) if state == "recording" else (235, 235, 245)
        t = big.render(title, True, tc)
        screen.blit(t, t.get_rect(center=(W // 2, 50)))

        if state == "recording":  # pulsing record dot
            pr = 10 + int(4 * (1 + np.sin(now * 6)))
            pygame.draw.circle(screen, (220, 40, 60), (W // 2 - t.get_width() // 2 - 26, 50), pr)

        # depth bars: one for your voice, or one per voice in the collective
        x0, bw = 70, W - 140
        melt_x = x0 + int(bw * MELT_START)
        y = 100
        rows = tracks if state in ("mine", "collective") else []
        if state == "stopping":
            rows = []
        for i, tr in enumerate(rows):
            bh = 26 if state == "mine" else 18
            d = tr.deep if tr.started else 0.0
            pygame.draw.rect(screen, (42, 42, 58), (x0, y, bw, bh), border_radius=6)
            pygame.draw.rect(screen, (56, 42, 78), (melt_x, y, x0 + bw - melt_x, bh), border_radius=6)
            u = float(np.clip((d - MELT_START) / (1 - MELT_START), 0, 1))
            col = (int(110 + 50 * u), int(170 - 60 * u), 255) if tr.started else (70, 70, 90)
            pygame.draw.rect(screen, col, (x0, y, int(bw * d), bh), border_radius=6)
            pygame.draw.line(screen, (190, 190, 210), (melt_x, y - 3), (melt_x, y + bh + 3), 2)
            if state == "collective":
                lit = tr is engine.spotlight and tr.deep < 1
                lab = small.render(f"voice {i + 1}", True, (255, 230, 150) if lit else (140, 140, 160))
                screen.blit(lab, (x0 - lab.get_width() - 8, y + 1))
            y += bh + 12
        if rows and state == "mine":
            tr = rows[0]
            pitch = tr.f0 * tr.target_ratio ** tr.deep
            stage = ("sinking - words still clear" if tr.deep < MELT_START else
                     "fading into the drone" if tr.deep < 1 else "full depth - holding here")
            info = font.render(f"depth {tr.deep * 100:3.0f}%     pitch {pitch:5.1f} Hz ({note_name(pitch)})",
                               True, (215, 215, 230))
            screen.blit(info, info.get_rect(center=(W // 2, y + 12)))
            sg = font.render(stage, True, (190, 190, 210))
            screen.blit(sg, sg.get_rect(center=(W // 2, y + 42)))
        if rows and state == "collective":
            started = sum(1 for tr in rows if tr.started)
            done = all(tr.deep >= 1 for tr in rows)
            spot = next((i + 1 for i, tr in enumerate(rows) if tr is engine.spotlight), None)
            txt = ("all voices chanting together" if done else
                   f"drifting between voices - now voice {spot}" if spot else "drifting between voices")
            sg = font.render(txt, True, (190, 190, 210))
            screen.blit(sg, sg.get_rect(center=(W // 2, y + 14)))

        # breathing circle with an orb per voice
        cx, cy = W // 2, 352
        depth = max((tr.deep for tr in tracks if tr.started), default=0.0)
        lvl = min(engine.level, 1.0)
        r = int(20 + 22 * depth + 18 * lvl)
        col = (int(150 - 90 * depth), int(200 - 150 * depth), int(255 - 60 * depth))
        if state == "recording":
            col = (220, 70, 90)
        for ring_i in range(int(1 + 3 * depth)):
            rr = r + 8 + ring_i * 8
            pygame.draw.circle(screen, tuple(int(c * 0.35 / (1 + ring_i * 0.6)) for c in col), (cx, cy), rr, 2)
        pygame.draw.circle(screen, col, (cx, cy), r)
        if state == "collective":
            live = [tr for tr in tracks if tr.started]
            for i, tr in enumerate(live):
                ang = now * 0.4 + i * 2 * np.pi / max(1, len(live))
                pygame.draw.circle(screen, (170, 120, 255),
                                   (cx + int((r + 34) * np.cos(ang)), cy + int((r + 34) * np.sin(ang))), 7)

        # flash message
        if now < flash_until:
            fm = font.render(flash, True, (250, 220, 140))
            screen.blit(fm, fm.get_rect(center=(W // 2, 478)))

        # collective slots + your recording's status
        n = engine.collective.count()
        for i in range(COLLECTIVE_SIZE):
            px = W // 2 - (COLLECTIVE_SIZE - 1) * 18 + i * 36
            if i < n:
                pygame.draw.circle(screen, (170, 120, 255), (px, 510), 10)
            else:
                pygame.draw.circle(screen, (80, 70, 110), (px, 510), 10, 2)
        cl = small.render(f"collective: {n} of {COLLECTIVE_SIZE}", True, (170, 150, 220))
        screen.blit(cl, cl.get_rect(center=(W // 2, 535)))

        # ---------- light sensors panel
        py = 570
        lv = serial_status.get("levels")
        heard = serial_status.get("heard_at", 0)
        if lv and time.time() - heard < 2:
            th = lv[2] if len(lv) > 2 else 1500
            for i, (name, v) in enumerate((("A0  record", lv[0]), ("A1  add", lv[1]))):
                y = py + i * 34
                bx, bw2 = 150, W - 320
                covered = v < th
                screen.blit(small.render(name, True, (170, 170, 185)), (40, y + 2))
                pygame.draw.rect(screen, (42, 42, 58), (bx, y, bw2, 20), border_radius=5)
                fillc = (240, 160, 80) if covered else (110, 200, 140)
                pygame.draw.rect(screen, fillc, (bx, y, int(bw2 * min(v, 4095) / 4095), 20), border_radius=5)
                tx = bx + int(bw2 * th / 4095)
                pygame.draw.line(screen, (240, 240, 255), (tx, y - 4), (tx, y + 24), 2)
                screen.blit(small.render(f"{v:4d}  {'COVERED' if covered else 'open'}", True,
                                         (240, 160, 80) if covered else (170, 170, 185)), (bx + bw2 + 10, y + 2))
            screen.blit(small.render(f"white line = threshold {th}   (covered must go below it)", True, (120, 120, 135)),
                        (150, py + 70))
        else:
            msg = ("no sensor readings - is chant_light uploaded with SHOW_LEVELS 1?"
                   if "connected" in serial_status["text"] else "no sensor readings - Arduino not connected")
            screen.blit(small.render(msg, True, (200, 120, 120)), (40, py + 20))
        last = serial_status.get("last")
        if last:
            ago = time.time() - last[1]
            screen.blit(small.render(f"last message from Arduino: {last[0]}  ({ago:.0f}s ago)", True, (150, 150, 170)),
                        (150, py + 92))

        legend = small.render("1 record / stop    2 add    3 play collective    4 stop sound", True, (130, 130, 145))
        screen.blit(legend, legend.get_rect(center=(W // 2, H - 58)))
        legend2 = small.render(f"hold 2: remove my recording      volume {engine.volume * 100:3.0f}%", True, (130, 130, 145))
        screen.blit(legend2, legend2.get_rect(center=(W // 2, H - 38)))
        ss = small.render(serial_status["text"] + "     ESC quit", True, (100, 100, 115))
        screen.blit(ss, ss.get_rect(center=(W // 2, H - 16)))
        pygame.display.flip()

    engine.close()
    pygame.quit()


if __name__ == "__main__":
    main()
