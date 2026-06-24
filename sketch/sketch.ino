
#include <Arduino.h>
#include "matrix.h"
#include "filtering.hpp"
#include "constants.h"
#include "neural.hpp"

#include "esp_camera.h"

#include "soc/soc.h"           // Disable brownour problems
#include "soc/rtc_cntl_reg.h"  // Disable brownour problems
#include "driver/rtc_io.h"

// Pin definition for CAMERA_MODEL_AI_THINKER || WROVER

#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22
#define LITTLE_LED_NUM    33

camera_fb_t * fb = NULL;

bool cameraInit() {
  
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0); //disable brownout detector

  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sscb_sda = SIOD_GPIO_NUM;
  config.pin_sscb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_GRAYSCALE;

  config.frame_size = FRAMESIZE_QVGA; // FRAMESIZE_ + QQVGA|QVGA|CIF|VGA|SVGA|XGA|SXGA|UXGA
  config.jpeg_quality = 0; // 0 means best quality
  config.fb_count = 1;

  return esp_camera_init(&config) == ESP_OK;
}

uint8_t * takePhoto(bool erase) {

  sensor_t * s = esp_camera_sensor_get();
  s->set_exposure_ctrl(s, 0);
  
  fb = esp_camera_fb_get();

  static uint8_t *datas;
  datas = (uint8_t *)fb->buf;

  // Print data by serial
  //if(!erase) for(int i = 0 ; i < fb->len; i++) {unsigned char c = datas[i]; int convertido = String(c).toInt(); Serial.println(convertido);}

  if(erase) {
    esp_camera_fb_return(fb); //return the frame buffer back to be reused
    return NULL;
  }
    
  return datas;
}

void setup() {
  Serial.begin(9600);

  pinMode(LITTLE_LED_NUM, OUTPUT);
  digitalWrite(LITTLE_LED_NUM, LOW);

  bool camera_OK = cameraInit();
  
  while(!camera_OK) {
    digitalWrite(LITTLE_LED_NUM, HIGH);
    delay(500);
    digitalWrite(LITTLE_LED_NUM, LOW);
    delay(500);
  }
}

int readNumber(Matrix<uint8> &fullImage, int order) {

  //Serial.println("Segmenting..."); ///////////////////////////////////////////////////////////////////

  Matrix<uint8> MSB1;
  fullImage.subMatrix(MSB1, coodsNumbers[order], coodsNumbers[order-1], digit_image_h, digit_image_w);

  //Serial.println("Filtering..."); ///////////////////////////////////////////////////////////////////

  allFilters(MSB1);
  
  //for(int i = 0 ; i < MSB1.length; i++) {unsigned char c = MSB1.getValue(i); int convertido = String(c).toInt(); Serial.println(convertido);}

  //Serial.println("Neural..."); ///////////////////////////////////////////////////////////////////

  int prediction = classifier(MSB1.data);
  //Serial.print("{BK,"); Serial.print(prediction); Serial.println("}"); // For external lcd screen

  return prediction;
}

void testML(void) {
  
  Serial.println("Loading...");
  
  Matrix<uint8> MSB1(digit_image_h, digit_image_w);
  for(int i = 0; i < MSB1.length; i++) MSB1.setValue(testData0[i], i);

  Serial.println("Filtering...");

  allFilters(MSB1);

  Serial.println("ML...");

  int prediction = classifier(MSB1.data);

  Serial.println("Result...");
  
  Serial.print("{BN,"); Serial.print(prediction); Serial.println("}");
}

void loop() {

  //testML();

  Serial.println("Processing..."); /////////////////////////////////////////////////////////////

  takePhoto(true); // the first photo isn't the best

  Matrix<uint8> fullImage(full_image_h, full_image_w);
  
  for(int i = 0; i < 5; i++) {
    uint8_t *sdata = takePhoto(false);
    
    fullImage.copydata(sdata);
    esp_camera_fb_return(fb);
  
    int dig1 = readNumber(fullImage, 1);
    int dig2 = readNumber(fullImage, 3);
    int dig3 = readNumber(fullImage, 5);
    int dig4 = readNumber(fullImage, 7);
    
    int dig5 = readNumber(fullImage, 9);
    int dig6 = readNumber(fullImage, 11);
    int dig7 = readNumber(fullImage, 13);
    int dig8 = readNumber(fullImage, 15);
  
    Serial.println("");
    Serial.print("Reading "); Serial.print(i); Serial.print(": ");  
    Serial.print(dig1); Serial.print(dig2); Serial.print(dig3); Serial.print(dig4); Serial.print(dig5); Serial.print(dig6); Serial.print(dig7); Serial.print(dig8); 
    Serial.println("");

    Serial.println("");
    Serial.print("{BK,");
    Serial.print(dig1); Serial.print(dig2); Serial.print(dig3); Serial.print(dig4); Serial.print(dig5); Serial.print(dig6); Serial.print(dig7); Serial.print(dig8); 
    Serial.print("}");
    Serial.println("");
  }

  Serial.println("");
  Serial.println("To Sleep ......"); //////////////////////////////////////////////////////////////

  rtc_gpio_hold_en(GPIO_NUM_4);
  esp_deep_sleep_start();
}
