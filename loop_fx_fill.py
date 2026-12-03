"""
loop_fx_fill.py - like loop_fx.py, but the hum (a stack of octaves of your own
pitch) is fed by a slow smear of your voice so it can sustain, and it only
fills in where the chant isn't - in pauses and in empty pitch ranges.

Controls
  SPACE or click button : start recording -> stop & loop -> (again) record a new loop
  Q / A        : reverb   up / down
  W / S        : deep     up / down (voice lowers toward 136.1 Hz; melts into a drone only at the very top)
  E / D        : distance farther / closer
  LEFT / RIGHT : pan
  R            : reset effects
  ESC          : quit

Hold a key to sweep the value smoothly.
"""
import numpy as np
import sounddevice as sd
import pygame
from scipy.signal import lfilter

SR = 44100
BLOCK = 2048  # bigger blocks = more breathing room for the effects (fewer dropouts)
# hum stack: (multiple of YOUR detected pitch, loudness)
OCTAVES = [(0.25, 0.5), (0.5, 1.0), (1.0, 0.6), (2.0, 0.3)]
HUM_LEVEL = 0.11  # raise/lower to taste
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


class SpectralFill:
    """Lets the hum through only where the chant ISN'T: frequency by frequency
    and moment by moment. Where the chant is loud the hum steps back; in the
    gaps (pauses, empty pitch ranges) it swells in."""

    N = 2048

    def __init__(self):
        self.H = self.N // 4
        self.win = np.hanning(self.N)
        self.wc = np.zeros(self.N)  # sliding windows of chant / hum
        self.wh = np.zeros(self.N)
        self.pc = np.zeros(0)
        self.ph = np.zeros(0)
        self.acc = np.zeros(self.N)
        self.ready = np.zeros(0)
        self.gain = np.ones(self.N // 2 + 1)
        self.ref = 1e-3

    def process(self, chant, hum):
        H = self.H
        self.pc = np.concatenate([self.pc, chant])
        self.ph = np.concatenate([self.ph, hum])
        out = []
        while len(self.pc) >= H:
            self.wc = np.concatenate([self.wc[H:], self.pc[:H]])
            self.wh = np.concatenate([self.wh[H:], self.ph[:H]])
            self.pc, self.ph = self.pc[H:], self.ph[H:]
            C = np.abs(np.fft.rfft(self.wc * self.win))
            C = np.convolve(C, np.ones(9) / 9, mode="same")  # think in regions, not single bins
            self.ref = max(C.max(), self.ref * 0.995)  # slowly-forgetting 'loudest chant'
            g = 1 - np.clip(C / (0.15 * self.ref), 0, 1)  # quiet region -> 1, busy -> 0
            self.gain = 0.7 * self.gain + 0.3 * g  # glide, no flicker
            self.acc += np.fft.irfft(np.fft.rfft(self.wh * self.win) * self.gain, self.N) * self.win
            out.append(self.acc[:H].copy())
            self.acc = np.concatenate([self.acc[H:], np.zeros(H)])
        self.ready = np.concatenate([self.ready] + out)
        n = len(chant)
        res, self.ready = self.ready[:n], self.ready[n:]
        return np.pad(res, (0, n - len(res)))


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
        self.res = [Resonator(self.f0 * m) for m, _ in OCTAVES]
        self.res_lp = OnePoleLowPass()
        self.drone_lp1 = OnePoleLowPass()
        self.drone_lp2 = OnePoleLowPass()
        self.hum_src = Stretch()
        self.fill = SpectralFill()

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
        self.res = [Resonator(self.f0 * m) for m, _ in OCTAVES]
        self.voice = PitchShifter()
        self.cloud = Stretch()
        self.drone_on = False
        self.hum_src = Stretch()
        self.fill = SpectralFill()
        target = TARGET_HZ if self.f0 >= TARGET_HZ else TARGET_HZ / 2  # always go down
        self.target_ratio = target / self.f0
        self.loop, self.pos = loop, 0
        self.state = "playing"

    # --- playback + effects (runs on the audio thread)
    def _out_cb(self, outdata, frames, time, status):
        if self.state != "playing":
            outdata.fill(0)
            return
        for k in self.params:  # glide toward targets -> no zipper noise
            self.smooth[k] += 0.3 * (self.params[k] - self.smooth[k])
        p = self.smooth
        d, deep = p["distance"], p["deep"]

        ratio = self.target_ratio ** deep  # pitch glides down to 136.1 Hz

        # your voice, lowered but still with its words
        voice = self.voice.process(self.loop, frames, ratio)

        # only in the last quarter of Deep: words melt into the drone
        melt = float(np.clip((deep - 0.75) / 0.25, 0, 1)) ** 1.5
        if melt > 0:
            if not self.drone_on:  # start smearing from where the voice is
                self.cloud.head = float(self.voice.head)
                self.drone_on = True
            drone = self.cloud.process(self.loop, frames, 1.0, ratio, self.rng)
            # soften the highs so stretched 's' sounds become air, not a whistle
            drone = self.drone_lp2.process(self.drone_lp1.process(drone, 2200), 2200)
        else:
            self.drone_on = False
            drone = np.zeros(frames)
        mix = voice * (1 - melt) + drone * melt

        # hum tuned to your own voice, growing with Deep
        # hum source: a slow smear of your un-shifted voice, so it keeps sounding
        # through pauses; the resonators pick out your pitch's octaves from it
        src = self.hum_src.process(self.loop, frames, 1.0, 1.0, self.rng)
        excite = self.res_lp.process(src, 900)
        hum = sum(r.process(excite, 0.9, damp=900) * g for r, (_, g) in zip(self.res, OCTAVES))
        ring = self.fill.process(mix, hum) * HUM_LEVEL * deep
        mix = mix + ring

        # distance: quieter + duller, relatively more room
        dry = self.lp2.process(mix, 18000 * (0.06 ** d)) / (1 + 4 * d)
        self.reverb.room = 0.84 + 0.12 * deep  # longer tail as it deepens
        send = min(1.0, p["reverb"] + 0.7 * d + 0.5 * melt)
        room = self.reverb.process(mix * send) * 0.6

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

def draw_bar(screen, font, y, label, value, keys, centered=False):
    x0, w, h = 160, 340, 18
    screen.blit(font.render(label, True, (220, 220, 220)), (40, y))
    pygame.draw.rect(screen, (60, 60, 70), (x0, y, w, h), border_radius=4)
    if centered:  # -1..1
        mid = x0 + w // 2
        pygame.draw.line(screen, (120, 120, 130), (mid, y), (mid, y + h))
        px = mid + value * (w // 2)
        pygame.draw.rect(screen, (120, 200, 255), (px - 5, y, 10, h), border_radius=3)
    else:  # 0..1
        pygame.draw.rect(screen, (120, 200, 255), (x0, y, int(w * value), h), border_radius=4)
    screen.blit(font.render(keys, True, (140, 140, 150)), (x0 + w + 16, y))


def main():
    pygame.init()
    screen = pygame.display.set_mode((640, 440))
    pygame.display.set_caption("Loop FX - gap-filling hum")
    font = pygame.font.SysFont(None, 26)
    big = pygame.font.SysFont(None, 40)
    clock = pygame.time.Clock()
    looper = Looper()
    looper.open_streams()
    button = pygame.Rect(200, 30, 240, 80)

    running = True
    while running:
        dt = clock.tick(60) / 1000
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_SPACE:
                    looper.toggle()
                elif ev.key == pygame.K_r:
                    looper.reset()
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and button.collidepoint(ev.pos):
                looper.toggle()

        # held keys sweep parameters
        k = pygame.key.get_pressed()
        rate = 0.6 * dt
        looper.nudge("reverb", (k[pygame.K_q] - k[pygame.K_a]) * rate, 0, 1)
        looper.nudge("deep", (k[pygame.K_w] - k[pygame.K_s]) * rate, 0, 1)
        looper.nudge("distance", (k[pygame.K_e] - k[pygame.K_d]) * rate, 0, 1)
        looper.nudge("pan", (k[pygame.K_RIGHT] - k[pygame.K_LEFT]) * rate * 2, -1, 1)

        # --- draw
        screen.fill((24, 24, 30))
        t = pygame.time.get_ticks() / 1000
        if looper.state == "recording":
            pulse = int(60 * (1 + np.sin(t * 6)))
            color, label = (170 + pulse // 2, 30, 40), "STOP"
        elif looper.state == "playing":
            color, label = (40, 140, 80), "RECORD NEW"
        else:
            color, label = (150, 40, 50), "RECORD"
        pygame.draw.rect(screen, color, button, border_radius=16)
        txt = big.render(label, True, (255, 255, 255))
        screen.blit(txt, txt.get_rect(center=button.center))

        if looper.state == "playing":
            status = f"looping {len(looper.loop) / SR:.1f}s   voice ~ {note_name(looper.f0)} -> chant {TARGET_HZ} Hz"
        elif looper.state == "recording":
            status = f"recording... {sum(map(len, looper.chunks)) / SR:.1f}s"
        else:
            status = "press SPACE or click to record"
        s = font.render(status, True, (200, 200, 200))
        screen.blit(s, s.get_rect(center=(320, 135)))

        # level meter
        pygame.draw.rect(screen, (60, 60, 70), (160, 160, 340, 8), border_radius=3)
        pygame.draw.rect(screen, (240, 200, 90), (160, 160, int(340 * min(looper.level, 1)), 8), border_radius=3)

        p = looper.params
        draw_bar(screen, font, 200, "Reverb", p["reverb"], "Q / A")
        draw_bar(screen, font, 240, "Deep", p["deep"], "W / S")
        draw_bar(screen, font, 280, "Distance", p["distance"], "E / D")
        draw_bar(screen, font, 320, "Pan", p["pan"], "<- / ->", centered=True)

        help_txt = font.render("R reset effects    ESC quit", True, (120, 120, 130))
        screen.blit(help_txt, help_txt.get_rect(center=(320, 400)))
        pygame.display.flip()

    looper.close()
    pygame.quit()


if __name__ == "__main__":
    main()
