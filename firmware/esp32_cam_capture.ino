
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
