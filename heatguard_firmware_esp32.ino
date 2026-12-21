/*
 * CPDM-HopKAN wearable — ESP32 multi-rate physiological logger (research prototype)
 * NOT a medical device. No induced heat exposure. IRB approval required for human data.
 *
 * Streams timestamped CSV over Serial (115200). Multi-rate sampling:
 *   PPG/BVP 64 Hz, ACC 32 Hz, EDA 4 Hz, skin+ambient temp 1 Hz.
 * Emits a per-sensor "present" flag so the model's quality/dropout gate can react.
 *
 * Sensors are read through thin stubs so this compiles without libraries; replace each
 * read_* stub with the real driver (MAX30102, MAX30205/MLX90632, SHT31, MPU-6050, GSR ADC).
 *
 * Host side: collect CSV -> 60s/10s windows -> 25 V2 features -> len-6 causal sequences ->
 * cpdm_hopkan_v3 inference -> alert / abstain.
 */
#include <Arduino.h>

// ---- pin/addr config (edit for your board) ----
const int PIN_EDA_ADC = 34;     // GSR analog
const int PIN_VIBRATE = 25;     // haptic alert
// I2C sensors share Wire (SDA/SCL default)

// ---- sample periods (micros) ----
const uint32_t T_PPG = 1000000UL / 64;   // 64 Hz
const uint32_t T_ACC = 1000000UL / 32;   // 32 Hz
const uint32_t T_EDA = 1000000UL / 4;    // 4 Hz
const uint32_t T_TMP = 1000000UL / 1;    // 1 Hz
uint32_t last_ppg=0,last_acc=0,last_eda=0,last_tmp=0;

// ---- sensor presence flags (set true when a real driver confirms the device) ----
bool have_ppg=false, have_acc=false, have_eda=false, have_tmp=false, have_amb=false;

// ===== sensor read stubs — REPLACE with real drivers =====
float read_bvp()      { return NAN; }                 // MAX30102 IR channel
void  read_acc(float&x,float&y,float&z){ x=y=z=NAN; }  // MPU-6050
float read_eda()      { return analogRead(PIN_EDA_ADC) * (3.3f/4095.0f); } // GSR volts
float read_skin_temp(){ return NAN; }                 // MAX30205 / MLX90632 (degC)
float read_amb_temp() { return NAN; }                 // SHT31 (degC)
float read_amb_humid(){ return NAN; }                 // SHT31 (%)

void detect_sensors() {
  // TODO: probe I2C addresses; set have_* accordingly. For now, EDA ADC always present.
  have_eda = true;
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_VIBRATE, OUTPUT); digitalWrite(PIN_VIBRATE, LOW);
  analogReadResolution(12);
  // Wire.begin(); // enable when I2C drivers added
  detect_sensors();
  // CSV header: t_ms,stream,val1,val2,val3,present
  Serial.println("t_ms,stream,v1,v2,v3,present");
}

void emit(const char* stream, float a, float b, float c, bool present) {
  Serial.print(millis());        Serial.print(',');
  Serial.print(stream);          Serial.print(',');
  Serial.print(a,4);             Serial.print(',');
  Serial.print(b,4);             Serial.print(',');
  Serial.print(c,4);             Serial.print(',');
  Serial.println(present ? 1 : 0);
}

// Host sends "ALERT\n" / "ABSTAIN\n" back over serial to drive the UX.
void poll_host_commands() {
  if (!Serial.available()) return;
  String s = Serial.readStringUntil('\n');
  if (s.startsWith("ALERT"))   { digitalWrite(PIN_VIBRATE, HIGH); delay(400); digitalWrite(PIN_VIBRATE, LOW); }
  // ABSTAIN -> (optional) a distinct short double-buzz or LED; left as TODO.
}

void loop() {
  uint32_t now = micros();
  if (now - last_ppg >= T_PPG) { last_ppg = now; emit("PPG", read_bvp(), NAN, NAN, have_ppg); }
  if (now - last_acc >= T_ACC) { last_acc = now; float x,y,z; read_acc(x,y,z); emit("ACC", x,y,z, have_acc); }
  if (now - last_eda >= T_EDA) { last_eda = now; emit("EDA", read_eda(), NAN, NAN, have_eda); }
  if (now - last_tmp >= T_TMP) { last_tmp = now; emit("TMP", read_skin_temp(), read_amb_temp(), read_amb_humid(), have_tmp || have_amb); }
  poll_host_commands();
}
