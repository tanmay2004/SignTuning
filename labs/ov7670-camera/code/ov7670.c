#include "rpi.h"
#include "ov7670.h"
#include "bit-support.h"
#include "gpio.h"
#include "i2c.h"
#include "mbox.h"

const uint32_t WAIT_TIME_MS = 100;

// set a single device register <reg> on device
// <addr> to value <v>
void imu_wr(uint8_t addr, uint8_t reg, uint8_t v) {
  uint8_t data[2];
  data[0] = reg;
  data[1] = v;
  i2c_write(addr, data, 2);
  // wait for the register to be written
  delay_ms(WAIT_TIME_MS);
}

void camera_register_setup(void) {
  trace("Start camera register setup...\n");

  // Register reset
  imu_wr(SLAVE_ADDR, REG_COM7, COM7_RESET);
  // Set internal clock to input clock
  imu_wr(SLAVE_ADDR, REG_CLKRC, 0x00);
  // Scaling pclk enable, pclk very slow
  imu_wr(SLAVE_ADDR, REG_SCALEPCLK, 0xF8);
  imu_wr(SLAVE_ADDR, REG_COM14, 0x18);

  // Setup control registers
  // 1. No downscaling (we want 480*640)
  imu_wr(SLAVE_ADDR, REG_SCALEDCW, 0x00);

  // 2. Set hsync rising/falling edge delay to 0
  imu_wr(SLAVE_ADDR, REG_HSYST, 0x00);
  imu_wr(SLAVE_ADDR, REG_HSYEN, 0x00);

  // 3. Set data format to RGB565 and data range 00-FF
  imu_wr(SLAVE_ADDR, REG_COM7, COM7_RGB);
  imu_wr(SLAVE_ADDR, REG_COM15, COM15_RGB565 | COM15_R00FF);

  // Setup other camera attributes you want! Read OV7670 p.11-26. 
  // I recommend setting following control register: 
  // 1. edge enhancement: REG_COM16, REG_EDGE
  // 2. denoise: REG_DNSTH
  // 3. black/white pixel correction: REG_REG76, REG_REG77
  // 4. Brightness and Contrast: REG_BRIGHT, REG_CONTRAS
  // 5. matrix coefficient: REG_CMATRIX1-6
  // 6. AEC/AGC control: REG_COM8, REG_COM9, REG_HAECC1-7
  // 7. gamma and UV saturation for better color: REG_COM13
  imu_wr(SLAVE_ADDR, REG_EDGE, 0x10);
  imu_wr(SLAVE_ADDR, REG_DNSTH, 0x10);

  trace("i2c setup done\n");
}

void wait_pos_edge(uint32_t pin) {
  while (gpio_read(pin));
  while (!gpio_read(pin));
}

void wait_neg_edge(uint32_t pin) {
  while (!gpio_read(pin));
  while (gpio_read(pin));
}


uint8_t read_byte(void) {
  // Reaad D0-D7 as a byte. 
  // You can make this faster!
  uint8_t byte = 0;
  // byte = gpio_read(D7) << 7 | gpio_read(D6) << 6 | gpio_read(D5) << 5 |
  //        gpio_read(D4) << 4 | gpio_read(D3) << 3 | gpio_read(D2) << 2 |
  //        gpio_read(D1) << 1 | gpio_read(D0);
  byte = bits_get(GET32(GPIO_READ_BANK0), D0, D7); // faster
  return byte;
}

// Get pixel values from gpio inputs
static inline struct RGB extract_rgb565() {
  struct RGB pixel;
  uint8_t byte1, byte2;

  // Get two bytes from gpio inputs
  // When you see a pclk rising edge, get a byte
  // Use wait_pos_edge() and wait_neg_edge(), or use GPIO_READ_BANK0 defined in ov7670.h
  // to make it faster
  wait_pos_edge(PCLK);
  byte1 = read_byte();

  wait_pos_edge(PCLK);
  byte2 = read_byte();

  // Assign pixel's value (r, g, b) by byte 1 and byte 2 
  // RGB565 format:
  // Byte 1: D7-D3 = Red[4:0], D2-D0 = Green[5:3]
  // Byte 2: D7-D5 = Green[2:0], D4-D0 = Blue[4:0]
  pixel.r = bits_get(byte1, 3, 7);
  pixel.g = (bits_get(byte1, 0, 2) << 3) | bits_get(byte2, 5, 7);
  pixel.b = bits_get(byte2, 0, 4);

  return pixel;
}

void camera_display(uint8_t *fb, uint32_t *height_offset) {
  while (1) {
    wait_neg_edge(VS);
    
    // Update offset for double buffering
    if (*height_offset == 0) {
      *height_offset = PHY_HEIGHT;
    } else {
      *height_offset = 0;
    }
    
    // Get pixels from camera
    for (int i = 0; i < IMAGE_HEIGHT; i++) {
      wait_pos_edge(HS);
      int line_offset = (i + *height_offset) * BYTES_PER_ROW;
      
      for (int j = 0; j < IMAGE_WIDTH; j++) {
        struct RGB pixel = extract_rgb565();
        int fb_idx = line_offset + 4*j;
        // assign pixel to frame buffer
        fb[fb_idx] = pixel.b;
        fb[fb_idx + 1] = pixel.g;
        fb[fb_idx + 2] = pixel.r;
        fb[fb_idx + 3] = 0xF0;
      }
    }
    
    rpi_set_virtual_offset(0, *height_offset);
  }
}

uint8_t get_grayscale(struct RGB pixel) {
  return (77 * pixel.r + 150 * pixel.g + 29 * pixel.b) >> 8;
}

// Print pixels' grayscaled value (downsampled).
// You can use the printed numbers to generate a .jpg image.
void print_camera_value_28x28() {
  uint8_t img_raw_buffer[IMAGE_HEIGHT * IMAGE_WIDTH] = {0};
  wait_neg_edge(VS);
  
  // Get pixels from camera
  for (int i = 0; i < IMAGE_HEIGHT; i++) {
    wait_pos_edge(HS);
    
    for (int j = 0; j < IMAGE_WIDTH; j++) {
      struct RGB pixel = extract_rgb565();
      // store RGB pixel as one 8-bit grayscale value
      img_raw_buffer[i * IMAGE_WIDTH + j] = get_grayscale(pixel);
    }
  }

  // Centre-crop to square then resize to 28x28 (nearest-neighbour)
  int crop_size = IMAGE_HEIGHT < IMAGE_WIDTH ? IMAGE_HEIGHT : IMAGE_WIDTH;
  int x0 = (IMAGE_WIDTH  - crop_size) / 2;
  int y0 = (IMAGE_HEIGHT - crop_size) / 2;

  for (int r = 0; r < 28; r++) {
    int src_y = y0 + r * crop_size / 28;
    for (int c = 0; c < 28; c++) {
      int src_x = x0 + c * crop_size / 28;
      printk("%u, ", img_raw_buffer[src_y * IMAGE_WIDTH + src_x]);
    }
    printk("\n");
  }
}

// Print pixels' grayscaled value.
// You can use the printed numbers to generate a .jpg image.
void print_camera_value() {
  uint8_t img_raw_buffer[IMAGE_HEIGHT * IMAGE_WIDTH] = {0};
  wait_neg_edge(VS);
  
  // Get pixels from camera
  for (int i = 0; i < IMAGE_HEIGHT; i++) {
    wait_pos_edge(HS);
    
    for (int j = 0; j < IMAGE_WIDTH; j++) {
      struct RGB pixel = extract_rgb565();
      // store RGB pixel as one 8-bit grayscale value
      img_raw_buffer[i * IMAGE_WIDTH + j] = get_grayscale(pixel);
    }
  }

  for (int i = 0; i < IMAGE_HEIGHT; i++) {
    for (int j = 0; j < IMAGE_WIDTH; j++) {
      printk("%u, ", img_raw_buffer[i * IMAGE_WIDTH + j]);
    }
    printk("\n");
  }
}