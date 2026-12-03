// chant_buttons.ino - Arduino Nano 33 IoT
//
// Four push buttons with PULL-DOWN resistors:
//   one side of each button -> 3.3V pin
//   other side -> the input pin, AND through a resistor (e.g. 10k) to GND
// Released = LOW, pressed = HIGH.
// (Use 3.3V, not 5V: the Nano 33 IoT's pins are 3.3V only.)
//
//   D2 -> 1  "REC"   record / stop        (sent on press)
//   D3 -> 2  "ADD"   add to collective    (sent on release, if not held)
//            "HOLD2" remove my recording  (sent once held HOLD_MS)
//   D4 -> 3  "PLAY"  play collective      (sent on press)
//   D5 -> 4  "STOP"  stop all sound       (sent on press)
//
// Volume knob (potentiometer): outer legs to 3.3V and GND, middle leg to A0.
//   sends "VOL n" (n = 0..100) whenever it moves, and once a second anyway
//   (so the computer knows the volume even if it starts after the Arduino).
//
// Messages go over USB serial at 115200 baud to chant_collective.py.
// The onboard LED lights while any button is held.

const int N = 4;
const int PINS[N] = {2, 3, 4, 5};
const char *TAPS[N] = {"REC", "ADD", "PLAY", "STOP"};
const char *HOLDS[N] = {NULL, "HOLD2", NULL, NULL};  // only button 2 has a hold
const unsigned long DEBOUNCE_MS = 30;
const unsigned long HOLD_MS = 2000;

int lastVol = -100;      // last volume sent (0..100)
float smoothRaw = -1;    // smoothed knob reading
unsigned long volSentAt = 0;

int lastReading[N] = {LOW, LOW, LOW, LOW};
int stableState[N] = {LOW, LOW, LOW, LOW};
unsigned long lastChange[N] = {0, 0, 0, 0};
unsigned long pressedAt[N] = {0, 0, 0, 0};
bool holdSent[N] = {false, false, false, false};

void setup() {
  Serial.begin(115200);
  pinMode(LED_BUILTIN, OUTPUT);
  for (int i = 0; i < N; i++) {
    pinMode(PINS[i], INPUT);  // external pull-down resistors
  }
}

void loop() {
  bool anyHeld = false;
  unsigned long now = millis();
  for (int i = 0; i < N; i++) {
    int reading = digitalRead(PINS[i]);
    if (reading != lastReading[i]) {
      lastChange[i] = now;
      lastReading[i] = reading;
    }
    // only accept a change once it has been steady for DEBOUNCE_MS
    if (now - lastChange[i] > DEBOUNCE_MS && reading != stableState[i]) {
      stableState[i] = reading;
      if (stableState[i] == HIGH) {             // pressed
        pressedAt[i] = now;
        holdSent[i] = false;
        if (HOLDS[i] == NULL) Serial.println(TAPS[i]);   // no hold: act immediately
      } else if (HOLDS[i] != NULL && !holdSent[i]) {     // released before HOLD_MS: a tap
        Serial.println(TAPS[i]);
      }
    }
    // held long enough: a hold (sent once, the release is then ignored)
    if (HOLDS[i] != NULL && stableState[i] == HIGH && !holdSent[i] && now - pressedAt[i] >= HOLD_MS) {
      Serial.println(HOLDS[i]);
      holdSent[i] = true;
    }
    if (stableState[i] == HIGH) anyHeld = true;
  }
  digitalWrite(LED_BUILTIN, anyHeld ? HIGH : LOW);

  // volume knob: smooth out jitter, send only real changes
  int raw = analogRead(A0);                  // 0..1023
  smoothRaw = (smoothRaw < 0) ? raw : smoothRaw * 0.9 + raw * 0.1;
  int vol = (int)(smoothRaw * 100.0 / 1023.0 + 0.5);
  if (abs(vol - lastVol) >= 2 || (vol != lastVol && (vol == 0 || vol == 100)) || millis() - volSentAt > 1000) {
    Serial.print("VOL ");
    Serial.println(vol);
    lastVol = vol;
    volSentAt = millis();
  }
  delay(2);
}
