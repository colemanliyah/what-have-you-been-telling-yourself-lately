"""
loop_fx_layers.py - like loop_fx_auto.py, but every recording leaves its chant behind.

Record -> it sinks on its own (words clear, then fades into the drone) and holds.
Record again -> the earlier chant keeps playing, but very quietly, while you
record. When you stop, the old chant swells back, and the new recording goes
through its own descent on top of it, fading into the chant underneath.
Up to MAX_LAYERS old chants are kept; beyond that the oldest slowly fades away.

  SPACE or click button : record / stop
  ESC                   : quit
"""
import threading
import numpy as np
import sounddevice as sd
import pygame
from scipy.signal import lfilter

SR = 44100
BLOCK = 2048  # bigger blocks = more breathing room for the effects (fewer dropouts)
RAMP_SECONDS = 20  # how long the descent to full depth takes
MAX_LAYERS = 4       # old chants kept underneath
DUCK_LEVEL = 0.05    # old chants' volume while you record (5%)
LAYER_LEVEL = 0.6    # old chants' volume under the new recording
MELT_START = 0.5   # point on the way down where words start fading into the drone
TARGET_HZ = 136.1  # the chant always lands on this note (C#3, the 'Om' tone)
DEFAULTS = dict(reverb=0.15, deep=0.0, distance=0.0, pan=0.0)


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


class ChantLayer:
    """A finished recording, held at full depth: its drone plus its own hum."""

    def __init__(self, loop, cloud, ratio, res, res_lp, lp1, lp2):
        self.loop, self.cloud, self.ratio = loop, cloud, ratio
        self.res, self.res_lp, self.lp1, self.lp2 = res, res_lp, lp1, lp2
        self.gain, self.target = 1.0, 1.0  # target 0 = fading away

    def process(self, frames, rng):
        drone = self.cloud.process(self.loop, frames, 1.0, self.ratio, rng)
        drone = 1.5 * self.lp2.process(self.lp1.process(drone, 2200), 2200)
        ring = self.res.process(self.res_lp.process(drone, 700), 0.88, damp=900) * 0.1
        self.gain += 0.05 * (self.target - self.gain)
        return (drone + ring) * self.gain


# ---------------------------------------------------------------- looper

class Looper:
    def __init__(self):
        self.state = "idle"  # idle | recording | playing
        self.chunks = []
        self.loop = None
        self.pos = 0
        self.in_stream = None
        self.out_stream = None
        self.level = 0.0
        self.params = dict(DEFAULTS)  # targets (set by keys)
        self.smooth = dict(DEFAULTS)  # what the audio actually uses
        self.reverb = Reverb()
        self.lp = OnePoleLowPass()
        self.lp2 = OnePoleLowPass()
        self.voice = PitchShifter()
        self.cloud = Stretch()
        self.drone_on = False
        self.target_ratio = 1.0
        self.rng = np.random.default_rng()
        self.f0 = 130.0
        self.res = Resonator(self.f0)
        self.res_lp = OnePoleLowPass()
        self.drone_lp1 = OnePoleLowPass()
        self.drone_lp2 = OnePoleLowPass()
        self.layers = []       # earlier chants, underneath
        self.bed_gain = 1.0    # their overall volume (ducks while recording)
        self.lock = threading.Lock()

    # --- controls
    def toggle(self):
        if self.state == "recording":
            self.stop_recording()
        else:
            self.start_recording()

    def reset(self):
        self.params.update(DEFAULTS)

    def nudge(self, name, amount, lo, hi):
        self.params[name] = float(np.clip(self.params[name] + amount, lo, hi))

    # --- streams: opened once and left running (WSL/ALSA dislikes restarting them)
    def open_streams(self):
        names = [d["name"] for d in sd.query_devices()]
        dev = "pulse" if "pulse" in names else None
        self.in_stream = sd.InputStream(device=dev, samplerate=SR, channels=1, blocksize=BLOCK,
                                        latency="high", callback=self._in_cb)
        self.out_stream = sd.OutputStream(device=dev, samplerate=SR, channels=2, blocksize=BLOCK,
                                          latency="high", callback=self._out_cb)
        self.in_stream.start()
        self.out_stream.start()

    # --- recording
    def start_recording(self):
        self.reset()                   # new recording starts from the default levels
        self.smooth.update(DEFAULTS)   # jump straight there, no glide
        with self.lock:
            if self.state == "playing":
                # the current recording becomes a layer underneath, at full depth
                self.layers.append(ChantLayer(self.loop, self.cloud, self.target_ratio, self.res,
                                              self.res_lp, self.drone_lp1, self.drone_lp2))
                alive = [l for l in self.layers if l.target > 0]
                for old in alive[:max(0, len(alive) - MAX_LAYERS)]:
                    old.target = 0.0  # oldest fades away
            self.chunks = []
            self.state = "recording"

    def _in_cb(self, indata, frames, time, status):
        if self.state == "recording":
            self.chunks.append(indata[:, 0].copy())
            self.level = float(np.abs(indata).max())

    def stop_recording(self):
        loop = np.concatenate(self.chunks).astype(np.float64) if self.chunks else np.zeros(0)
        if len(loop) < SR * 0.2:  # too short to bother
            self.state = "idle"
            return
        peak = np.abs(loop).max()
        if peak > 1e-3:
            loop *= 0.8 / peak  # normalize
        # cut the quiet bits before you start talking and after you stop
        win = int(0.01 * SR)
        env = np.sqrt(np.convolve(loop ** 2, np.ones(win) / win, mode="same"))
        loud = np.nonzero(env > 0.03)[0]
        if len(loud):
            pad = int(0.02 * SR)
            loop = loop[max(0, loud[0] - pad):loud[-1] + pad]
        if len(loop) < SR * 0.2:
            self.state = "idle"
            return
        fade = int(0.005 * SR)  # 5 ms fades so the loop seam doesn't click
        ramp = np.linspace(0, 1, fade)
        loop[:fade] *= ramp
        loop[-fade:] *= ramp[::-1]
        # tune the hum to your voice, an octave down (same note the chant sinks to)
        self.f0 = detect_pitch(loop)
        self.res = Resonator(self.f0 / 2)
        self.voice = PitchShifter()
        self.cloud = Stretch()
        self.res_lp = OnePoleLowPass()
        self.drone_lp1 = OnePoleLowPass()
        self.drone_lp2 = OnePoleLowPass()
        self.drone_on = False
        target = TARGET_HZ if self.f0 >= TARGET_HZ else TARGET_HZ / 2  # always go down
        self.target_ratio = target / self.f0
        self.loop, self.pos = loop, 0
        self.state = "playing"

    # --- playback + effects (runs on the audio thread)
    def _out_cb(self, outdata, frames, time, status):
        with self.lock:
            state = self.state
            self.layers = [l for l in self.layers if l.target > 0 or l.gain > 1e-3]
            layers = list(self.layers)

        # old chants: quiet while recording, swell back (over a few seconds) after
        if state == "recording":
            self.bed_gain += 0.3 * (DUCK_LEVEL - self.bed_gain)
        else:
            self.bed_gain += 0.03 * (1.0 - self.bed_gain)
        bed = np.zeros(frames)
        if layers:
            bed = sum(l.process(frames, self.rng) for l in layers)
            bed *= self.bed_gain * LAYER_LEVEL / np.sqrt(len(layers))  # more layers, not louder

        if state != "playing":
            room = self.reverb.process(bed * 0.6) * 0.6
            outdata[:, 0] = np.tanh(bed * 0.707 + room)
            outdata[:, 1] = np.tanh(bed * 0.707 + room)
            if state != "recording":
                self.level = float(np.abs(outdata).max())
            return

        for k in self.params:  # glide toward targets -> no zipper noise
            self.smooth[k] += 0.3 * (self.params[k] - self.smooth[k])
        p = self.smooth
        d, deep = p["distance"], p["deep"]

        ratio = self.target_ratio ** deep  # pitch glides down to 136.1 Hz

        # your voice, lowered but still with its words
        voice = self.voice.process(self.loop, frames, ratio)

        # second half of the descent: words fade gradually into the drone
        u = float(np.clip((deep - MELT_START) / (1 - MELT_START), 0, 1))
        melt = u * u * (3 - 2 * u)  # smooth S-curve: eases in and eases out
        if melt > 0:
            if not self.drone_on:  # start smearing from where the voice is
                self.cloud.head = float(self.voice.head)
                self.drone_on = True
            # the drone starts almost in step with your words and stretches out
            # more and more as it takes over, so there's no sudden change
            drone = self.cloud.process(self.loop, frames, melt, ratio, self.rng)
            # soften the highs so stretched 's' sounds become air, not a whistle
            drone = self.drone_lp2.process(self.drone_lp1.process(drone, 2200), 2200)
        else:
            self.drone_on = False
            drone = np.zeros(frames)
        # equal-power crossfade: no dip in loudness halfway through
        mix = voice * np.cos(melt * np.pi / 2) + 1.5 * drone * np.sin(melt * np.pi / 2)

        # hum tuned to your own voice, growing with Deep
        ring = self.res.process(self.res_lp.process(mix, 700), 0.88 * deep, damp=900) * 0.1 * deep
        mix = mix + ring

        # distance: quieter + duller, relatively more room
        dry = self.lp2.process(mix, 18000 * (0.06 ** d)) / (1 + 4 * d) + bed
        self.reverb.room = 0.84 + 0.12 * deep  # longer tail as it deepens
        send = min(1.0, p["reverb"] + 0.7 * d + 0.5 * melt)
        room = self.reverb.process(mix * send + bed * 0.6) * 0.6

        # equal-power pan; the room stays around you
        theta = (p["pan"] + 1) * np.pi / 4
        gl, gr = np.cos(theta), np.sin(theta)
        outdata[:, 0] = np.tanh(dry * gl + room)
        outdata[:, 1] = np.tanh(dry * gr + room)
        self.level = float(np.abs(outdata).max())

    def _close(self, attr):
        stream = getattr(self, attr)
        if stream is not None:
            stream.stop()
            stream.close()
            setattr(self, attr, None)

    def close(self):
        self._close("in_stream")
        self._close("out_stream")


# ---------------------------------------------------------------- UI

def stage_text(deep):
    if deep < 0.02:
        return "your voice, as recorded"
    if deep < MELT_START:
        return "sinking - words still clear"
    if deep < 0.999:
        return "fading into the drone"
    return "full depth - holding here"


def main():
    pygame.init()
    W, H = 640, 540
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Loop FX - layers")
    font = pygame.font.SysFont(None, 26)
    big = pygame.font.SysFont(None, 40)
    clock = pygame.time.Clock()
    looper = Looper()
    looper.open_streams()
    button = pygame.Rect(200, 30, 240, 80)
    play_start, prev_state = None, looper.state

    running = True
    while running:
        clock.tick(60)
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                running = False
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_SPACE:
                looper.toggle()
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and button.collidepoint(ev.pos):
                looper.toggle()

        # --- the automatic descent
        now = pygame.time.get_ticks() / 1000
        if looper.state == "playing" and prev_state != "playing":
            play_start = now
        prev_state = looper.state
        elapsed = now - play_start if (looper.state == "playing" and play_start is not None) else 0.0
        looper.params["deep"] = min(1.0, elapsed / RAMP_SECONDS)
        deep = looper.smooth["deep"]  # what you're actually hearing

        # --- draw
        screen.fill((24, 24, 30))
        if looper.state == "recording":
            pulse = int(60 * (1 + np.sin(now * 6)))
            color, label = (170 + pulse // 2, 30, 40), "STOP"
        elif looper.state == "playing":
            color, label = (40, 140, 80), "RECORD NEW"
        else:
            color, label = (150, 40, 50), "RECORD"
        pygame.draw.rect(screen, color, button, border_radius=16)
        txt = big.render(label, True, (255, 255, 255))
        screen.blit(txt, txt.get_rect(center=button.center))

        if looper.state == "playing":
            status = f"looping {len(looper.loop) / SR:.1f}s   voice ~ {note_name(looper.f0)}"
        elif looper.state == "recording":
            status = f"recording... {sum(map(len, looper.chunks)) / SR:.1f}s"
        else:
            status = "press SPACE or click to record"
        st = font.render(status, True, (200, 200, 200))
        screen.blit(st, st.get_rect(center=(W // 2, 135)))
        n_layers = sum(1 for l in looper.layers if l.target > 0)
        if n_layers:
            lay = f"{n_layers} chant layer{'s' if n_layers > 1 else ''} underneath"
            if looper.state == "recording":
                lay += " - quieted while you record"
            lt2 = font.render(lay, True, (170, 150, 220))
            screen.blit(lt2, lt2.get_rect(center=(W // 2, H - 22)))

        # depth bar: clear-words zone, then melt zone
        x0, y0, bw, bh = 60, 175, W - 120, 26
        melt_x = x0 + int(bw * MELT_START)
        pygame.draw.rect(screen, (45, 45, 60), (x0, y0, bw, bh), border_radius=6)
        pygame.draw.rect(screen, (60, 45, 80), (melt_x, y0, x0 + bw - melt_x, bh), border_radius=6)
        u = float(np.clip((deep - MELT_START) / (1 - MELT_START), 0, 1))  # colour fades too
        fill_col = (int(110 + 50 * u), int(170 - 60 * u), 255)
        pygame.draw.rect(screen, fill_col, (x0, y0, int(bw * deep), bh), border_radius=6)
        pygame.draw.line(screen, (200, 200, 220), (melt_x, y0 - 4), (melt_x, y0 + bh + 4), 2)
        screen.blit(font.render("words clear", True, (140, 140, 160)), (x0, y0 + bh + 6))
        mt = font.render("fading into drone", True, (140, 140, 160))
        screen.blit(mt, (melt_x + 6, y0 + bh + 6))

        # numbers: depth %, time, current pitch
        if looper.state == "playing":
            left = max(0.0, RAMP_SECONDS - elapsed)
            timing = f"{int(left)}s to full depth" if left > 0 else "holding at full depth"
            pitch = looper.f0 * looper.target_ratio ** deep
            line = f"depth {deep * 100:3.0f}%     pitch {pitch:5.1f} Hz ({note_name(pitch)})     {timing}"
        else:
            line = "depth   0%"
        lt = font.render(line, True, (220, 220, 230))
        screen.blit(lt, lt.get_rect(center=(W // 2, 245)))
        stage = "full depth - holding here" if elapsed >= RAMP_SECONDS else stage_text(deep)
        sg = big.render(stage if looper.state == "playing" else "", True, (230, 230, 240))
        screen.blit(sg, sg.get_rect(center=(W // 2, 280)))

        # breathing circle: pulses with the sound, grows darker and wider as it sinks
        cx, cy = W // 2, 410
        lvl = min(looper.level, 1.0) if looper.state != "idle" else 0.0
        r = int(18 + 22 * deep + 18 * lvl)
        col = (int(150 - 90 * deep), int(200 - 150 * deep), int(255 - 60 * deep))
        for ring_i in range(int(1 + 3 * deep)):  # soft halo rings appear as it deepens
            rr = r + 8 + ring_i * 8
            shade = tuple(int(c * 0.35 / (1 + ring_i * 0.6)) for c in col)
            pygame.draw.circle(screen, shade, (cx, cy), rr, 2)
        pygame.draw.circle(screen, col, (cx, cy), r)

        # one small orb per old chant, slowly circling; dims while ducked / fading
        layers = list(looper.layers)
        for li, layer in enumerate(layers):
            ang = now * 0.4 + li * 2 * np.pi / max(1, len(layers))
            ox, oy = cx + int((r + 34) * np.cos(ang)), cy + int((r + 34) * np.sin(ang))
            b = 0.25 + 0.75 * min(1.0, looper.bed_gain * layer.gain)
            pygame.draw.circle(screen, (int(170 * b), int(120 * b), int(255 * b)), (ox, oy), 7)

        screen.blit(font.render("ESC quit", True, (110, 110, 120)), (16, H - 28))
        pygame.display.flip()

    looper.close()
    pygame.quit()


if __name__ == "__main__":
    main()
