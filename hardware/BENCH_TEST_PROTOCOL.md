# Bench Bring-up & Test Protocol — HeatGuard/CPDM-HopKAN Wearable

_Last updated: 2026-07-18. Maps 1:1 to the milestones in `HARDWARE_PLAN.md`._
_Research prototype. No induced heat strain on humans. IRB before any human data beyond the
builder's own safe at-rest self-test._

## 0. One-time setup
1. Install Arduino IDE + the **esp32** board package (Boards Manager → "esp32" by Espressif).
2. Library Manager → install: **SparkFun MAX3010x**, **Adafruit SHT31**, **Adafruit MPU6050**,
   **Adafruit Unified Sensor** (and **Adafruit SSD1306 + GFX** if using the OLED).
3. Select board "ESP32S3 Dev Module", correct COM port, upload speed 115200.

## 1. I2C scan (proves the bus + addresses) — Milestone 1a
Flash the stock **File → Examples → Wire → i2c_scanner** (set `Wire.begin(8,9)` for the S3).
- **PASS:** serial shows `0x44` (SHT31), `0x48` (MAX30205), `0x57` (MAX30102), `0x68` (MPU-6050).
- **FAIL → fix:** missing address = check power + SDA/SCL + pull-ups; collision = re-strap MAX30205.

## 2. Per-sensor sanity (serial plotter) — Milestone 1b
Flash `heatguard_firmware_v2.ino`. Open Serial Monitor at 115200. Confirm the `# boot ...`
line shows `ppg=1 temp=1 amb=1 acc=1`. Then sanity-check each stream:
| Stream | Expected sane value | Quick test |
|---|---|---|
| PPG (IR) | large positive count, pulsatile | finger on sensor → visible oscillation at ~1 Hz |
| TMP v1 (skin) | 30–36 °C on skin | warm the sensor → value rises |
| TMP v2 (ambient) | room temp ~20–26 °C | breathe on SHT31 → temp + RH jump |
| ACC x,y,z | ~9.8 m/s² on one axis at rest | rotate board → gravity moves between axes |
| EDA volts | 0.1–3.2 V band, present=1 | remove one electrode → present flips to 0 |

## 3. Timed multi-rate logging — Milestone 2
Run the host logger: `python host_logger.py --port COM5 --seconds 120 --out bench_log.csv`
(macOS/Linux: `--port /dev/ttyUSB0`). At the end it prints per-stream measured Hz.
- **PASS:** PPG ≈ 64, ACC ≈ 32, EDA ≈ 4, TMP ≈ 1 (±10%), and **0 dropouts** while all sensors
  are seated. Save the printed rate table — it's evidence for the paper's "sampling design".

## 4. End-to-end latency (live inference) — Milestone 3
On the host, chain: logger → 60 s/10 s windowing → 25 V2 features → len-6 sequences →
`cpdm_hopkan_v3` inference. Time from "window closes" to "risk emitted".
- Record median + p95 latency. Target: comfortably < the 10 s stride so inference keeps up.

## 5. Battery-life log — Milestone 4a
Run on the LiPo (USB unplugged), logging continuously until brownout. Record wall-clock
runtime and mAh. This is the battery claim for the paper.

## 6. Sensor-dropout demo — Milestone 4b (ties to a headline result)
While logging, **physically unplug the EDA electrode**, wait 30 s, replug.
- **Expected:** `present` flag for EDA → 0 during removal; the model **degrades gracefully /
  abstains** rather than firing a false alert. This mirrors the offline finding that EDA
  removal hurts PR most while the abstention layer (B6_full) absorbs it. Capture the trace.

## 7. (IRB permitting) safe self-log — Milestone 5
Builder-only, at rest + light activity, **no heat stress**. Confirms the full chain on real
skin. Any data beyond this needs ethics/IRB approval and a supervised stop-early protocol.

## Evidence to capture for the paper hardware section
- I2C scan screenshot (addresses) · measured-rate table (step 3) · latency stats (step 4) ·
  battery runtime (step 5) · annotated dropout trace (step 6) · a photo of the assembled unit.
