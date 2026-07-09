"""ESP32-CAM configuration template for agricultural field image capture."""

# Pin mapping reference for ESP32-CAM (AI-Thinker module)
ESP32_CAM_CONFIG = {
    "module": "AI-Thinker ESP32-CAM",
    "resolution": "SVGA (800x600)",
    "jpeg_quality": 10,
    "flash_gpio": 4,
    "capture_interval_sec": 300,
    "max_offline_images": 500,
    "wifi_ssid": "<FARM_WIFI>",
    "upload_endpoint": "http://<edge-server>:8080/api/capture",
}

ARDUINO_SKETCH_HEADER = '''
// AgriVision ESP32-CAM Field Capture — upload to ESP32-CAM module
// Captures JPEG images at configurable intervals for offline disease analysis
#include "esp_camera.h"
#include <WiFi.h>
#include <HTTPClient.h>

#define FLASH_LED_PIN 4
const char* ssid = "FARM_WIFI";
const char* serverUrl = "http://edge-server:8080/api/capture";

void setup() {
  Serial.begin(115200);
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.frame_size = FRAMESIZE_SVGA;
  config.jpeg_quality = 10;
  esp_camera_init(&config);
  WiFi.begin(ssid, "password");
}

void loop() {
  camera_fb_t* fb = esp_camera_fb_get();
  // POST fb->buf to serverUrl or save to SD card
  esp_camera_fb_return(fb);
  delay(300000);  // 5 min interval
}
'''

def write_arduino_template(path="firmware/esp32_cam_capture.ino"):
    from pathlib import Path
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(ARDUINO_SKETCH_HEADER)
    return p
