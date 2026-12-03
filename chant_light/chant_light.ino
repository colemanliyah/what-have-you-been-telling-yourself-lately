// chant_light.ino - Arduino Nano 33 IoT, two photoresistors instead of buttons.
//
// Wiring (each sensor): 3.3V -> photoresistor -> pin, and pin -> resistor (e.g. 10k) -> GND.
//   A0 = sensor 1, A1 = sensor 2. "Covered" = reading below THRESHOLD.
//   (If covering makes the number go UP instead, swap the photoresistor and resistor.)
//
//   cover A0          -> start recording      sends "RECSTART"
//   uncover A0        -> stop + play back     sends "RECSTOP"
//   cover A1          -> add to collective    sends "ADD"
//   cover both        -> play collective      sends "PLAY"
//   uncover either    -> stop the collective  sends "STOP"
//
// When one sensor goes dark it waits GRACE_MS to see if the other one does too.
// "Both covered" always wins: if a recording already started, it's cancelled
// and the collective plays instead.
// SHOW_LEVELS 1 sends live readings ("LEVELS a0 a1 threshold") 5x a second;
// chant_collective_light.py shows them on screen. Set 0 to turn off.
// Messages go over USB serial at 115200 baud to chant_collective_light.py.

#define SHOW_LEVELS 1

const int THRESHOLD = 1500;           // 0..4095 (12-bit readings)
const int HYSTERESIS = 100;           // must rise above THRESHOLD + this to count as uncovered
const unsigned long STEADY_MS = 60;   // a change must last this long (ignores flicker)
const unsigned long GRACE_MS = 500;   // time to cover the second sensor for "both"

enum Mode { IDLE, PENDING, RECORDING, ADDED, BOTH, WAIT_CLEAR };
Mode mode = IDLE;
unsigned long pendingSince = 0;

bool dark[2] = {false, false};        // debounced state
bool rawDark[2] = {false, false};
unsigned long rawSince[2] = {0, 0};
unsigned long shownAt = 0;

void readSensors(unsigned long now) {
  const int pins[2] = {A0, A1};
  for (int i = 0; i < 2; i++) {
    int v = analogRead(pins[i]);
    bool d = dark[i] ? (v < THRESHOLD + HYSTERESIS) : (v < THRESHOLD);
    if (d != rawDark[i]) {
      rawDark[i] = d;
      rawSince[i] = now;
    }
    if (rawDark[i] != dark[i] && now - rawSince[i] >= STEADY_MS) dark[i] = rawDark[i];
  }
#if SHOW_LEVELS
  if (now - shownAt > 200) {
    shownAt = now;
    Serial.print("LEVELS ");
    Serial.print(analogRead(A0));
    Serial.print(" ");
    Serial.print(analogRead(A1));
    Serial.print(" ");
    Serial.println(THRESHOLD);
  }
#endif
}

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);           // 0..4095, so THRESHOLD 1500 makes sense
  pinMode(LED_BUILTIN, OUTPUT);
}

void loop() {
  unsigned long now = millis();
  readSensors(now);

  switch (mode) {
    case IDLE:
      if (dark[0] || dark[1]) { mode = PENDING; pendingSince = now; }
      break;

    case PENDING:                      // one is dark - is the other coming too?
      if (dark[0] && dark[1]) {
        Serial.println("PLAY");
        mode = BOTH;
      } else if (now - pendingSince >= GRACE_MS) {
        if (dark[0])      { Serial.println("RECSTART"); mode = RECORDING; }
        else if (dark[1]) { Serial.println("ADD");      mode = ADDED; }
        else              { mode = IDLE; }   // just a flicker
      }
      break;

    case RECORDING:
      if (dark[1]) {                   // other sensor covered too: cancel, play collective
        Serial.println("STOP");
        Serial.println("PLAY");
        mode = BOTH;
      } else if (!dark[0]) {
        Serial.println("RECSTOP");
        mode = WAIT_CLEAR;
      }
      break;

    case ADDED:
      if (dark[0]) { Serial.println("PLAY"); mode = BOTH; }   // both covered
      else if (!dark[1]) mode = WAIT_CLEAR;
      break;

    case BOTH:
      if (!dark[0] || !dark[1]) { Serial.println("STOP"); mode = WAIT_CLEAR; }
      break;

    case WAIT_CLEAR:                   // both uncovered before anything new starts
      if (!dark[0] && !dark[1]) mode = IDLE;
      break;
  }

  digitalWrite(LED_BUILTIN, (dark[0] || dark[1]) ? HIGH : LOW);
  delay(5);
}
