// labs/signtuning.c
//
// SignTuning: real-time ASL fingerspelling with on-device fine-tuning.
//
// Start-up sequence:
//   1. Initialise camera (OV7670), SD card, and FAT32 filesystem.
//   2. Load pretrained weights from MODEL.BIN; fall back to random He-init
//      if the file is absent or malformed.
//
// Per-capture loop:
//   1. Press Enter to capture a 28x28 greyscale frame from the OV7670.
//   2. Run inference; print the predicted ASL letter.
//   3. User confirms the label (Enter = accept prediction, letter = correct,
//      's' = skip training for this sample, 'q' = quit).
//   4. FAT32 write: append [label, pixels[784]] to TRAINC.BIN.
//   5. Backprop: one SGD step with lr=0.01 to personalise the model.
//
// Build requires (in addition to the normal Pi build):
//   -I labs/ov7670-camera/code
//   -I labs/asl-inference-train
//   -I labs/fat32-read-write/code
//   Link: ov7670.o ov7670_init.o asl-train.o fat32.o pi-sd.o mbr.o ...
//   Compiler flag: -DASL_USE_FLOAT

#include "rpi.h"
#include "ov7670.h"
#include "asl-train.h"
#include "fat32.h"
#include "pi-sd.h"

// File on SD card that accumulates user-captured training samples.
#define TRAINING_FILE  "TRAINC.BIN"
// Pre-trained weight binary (Q10 format produced by the Python export).
#define MODEL_FILE     "MODEL.BIN"
// SGD learning rate — matches the rate used during pre-training runs.
#define LEARNING_RATE  0.01f

// -----------------------------------------------------------------------
// printk_float: print a float as "prefix%d.%04d" (Pi's printk has no %f).
// -----------------------------------------------------------------------
static void printk_float(const char *prefix, float v) {
    int neg = (v < 0.0f);
    if (neg) v = -v;
    int whole = (int)v;
    int frac  = (int)((v - (float)whole) * 10000.0f + 0.5f);
    if (frac >= 10000) { whole++; frac = 0; }
    char s[5]; s[4] = '\0';
    s[3] = '0' + frac % 10; frac /= 10;
    s[2] = '0' + frac % 10; frac /= 10;
    s[1] = '0' + frac % 10; frac /= 10;
    s[0] = '0' + frac % 10;
    if (neg) printk("%s-%d.%s", prefix, whole, s);
    else     printk("%s%d.%s",  prefix, whole, s);
}

// -----------------------------------------------------------------------
// char_to_label: map an ASCII letter to an asl_labels[] index (0-23).
//
// asl_labels[] covers A-Y with J omitted (J and Z require motion):
//   A=0, B=1, ..., I=8, K=9, L=10, ..., Y=23
//
// Returns -1 if the character is not a recognised ASL static letter.
// -----------------------------------------------------------------------
static int char_to_label(char c) {
    // Normalise to upper case.
    if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
    // Outside A-Y entirely (Z, digits, punctuation …)
    if (c < 'A' || c > 'Y') return -1;
    // J requires motion; Z is beyond Y so already excluded above.
    if (c == 'J') return -1;
    // Map: A-I → 0-8 unchanged; K-Y → 9-23 (shift down by 1 for missing J).
    int idx = (int)(c - 'A');
    if (idx > 8) idx -= 1;
    return idx;
}

// -----------------------------------------------------------------------
// capture_28x28: read one full frame from the OV7670 and produce a
// 28x28 grayscale image in img[784].
//
// Pipeline:
//   OV7670 RGB565 (640x480) → grayscale → centre-crop → 28x28 (NN resize)
//
// The static raw[] buffer (300 KB) lives in BSS, not the stack.
// -----------------------------------------------------------------------
static void capture_28x28(uint8_t img[784]) {
    // Full-resolution grayscale scratch buffer (IMAGE_HEIGHT x IMAGE_WIDTH).
    static uint8_t raw[IMAGE_HEIGHT * IMAGE_WIDTH];

    // Wait for the falling edge of VS (start of a new frame).
    wait_neg_edge(VS);

    for (int row = 0; row < IMAGE_HEIGHT; row++) {
        // HS rising edge marks the start of a new scan line.
        wait_pos_edge(HS);

        for (int col = 0; col < IMAGE_WIDTH; col++) {
            // RGB565: two bytes per pixel, latched on consecutive PCLK
            // rising edges (same protocol as ov7670.c:extract_rgb565).
            wait_pos_edge(PCLK);
            uint8_t b1 = read_byte();
            wait_pos_edge(PCLK);
            uint8_t b2 = read_byte();

            // Unpack RGB565 bit fields:
            //   byte1 [7:3] = R[4:0]   (5 bits)
            //   byte1 [2:0] + byte2 [7:5] = G[5:0]  (6 bits)
            //   byte2 [4:0] = B[4:0]   (5 bits)
            uint8_t r = (b1 >> 3) & 0x1F;
            uint8_t g = (uint8_t)(((b1 & 0x07) << 3) | ((b2 >> 5) & 0x07));
            uint8_t b = b2 & 0x1F;

            // Luminance weighting — same coefficients as ov7670.c:get_grayscale.
            // Equivalent to 0.299R + 0.587G + 0.114B (integer arithmetic).
            raw[row * IMAGE_WIDTH + col] =
                (uint8_t)((77u * (unsigned)r +
                          150u * (unsigned)g +
                           29u * (unsigned)b) >> 8);
        }
    }

    // Centre-crop to a square (480x480) then nearest-neighbour downsample
    // to 28x28.  Matches the preprocessing described in CAMERA.md.
    int crop = (IMAGE_HEIGHT < IMAGE_WIDTH) ? IMAGE_HEIGHT : IMAGE_WIDTH;
    int x0   = (IMAGE_WIDTH  - crop) / 2;
    int y0   = (IMAGE_HEIGHT - crop) / 2;

    for (int r = 0; r < 28; r++) {
        int src_y = y0 + r * crop / 28;
        for (int c = 0; c < 28; c++) {
            int src_x = x0 + c * crop / 28;
            img[r * 28 + c] = raw[src_y * IMAGE_WIDTH + src_x];
        }
    }
}

// -----------------------------------------------------------------------
// save_training_sample: append one labelled sample to TRAINING_FILE.
//
// File format (same as TESTD.BIN / CAMERA.md spec):
//   [uint32_t n_images]
//   [uint8_t  label_0][uint8_t pixels_0[784]]
//   [uint8_t  label_1][uint8_t pixels_1[784]]
//   ...
//
// Strategy: read existing file (or treat as empty), allocate a new
// buffer = old content + one 785-byte record, update the count header,
// and write the whole thing back.
// -----------------------------------------------------------------------
static void save_training_sample(fat32_fs_t *fs, pi_dirent_t *root,
                                  int label, const uint8_t img[784]) {
    // Try to read existing training data.
    pi_file_t *existing = fat32_read(fs, root, TRAINING_FILE);

    uint32_t n_old  = 0;
    uint32_t old_sz = 4;   // minimum valid file = 4-byte count header

    if (existing && existing->n_data >= 4) {
        n_old  = *(uint32_t *)existing->data;
        old_sz = (uint32_t)existing->n_data;
    }

    uint32_t n_new  = n_old + 1;
    uint32_t new_sz = 4u + n_new * 785u;   // header + all records

    char *buf = kmalloc(new_sz);
    if (!buf) {
        printk("ERROR: kmalloc(%u) failed for training file\n", new_sz);
        return;
    }

    // Copy any existing image records (skip the old 4-byte count).
    if (old_sz > 4) {
        memcpy(buf + 4, (char *)existing->data + 4, old_sz - 4);
    }

    // Write the updated sample count at the start of the file.
    *(uint32_t *)buf = n_new;

    // Append the new sample immediately after the last existing record.
    uint32_t tail   = old_sz;   // byte offset for the new record
    buf[tail]       = (char)(uint8_t)label;
    memcpy(buf + tail + 1, img, 784);

    // Create the file on disk if this is the first write.
    if (!existing || existing->n_data < 4) {
        fat32_create(fs, root, TRAINING_FILE, /*is_dir=*/0);
    }

    pi_file_t out;
    out.data    = buf;
    out.n_data  = new_sz;
    out.n_alloc = new_sz;

    if (fat32_write(fs, root, TRAINING_FILE, &out) == 0) {
        printk("Saved sample #%u (label=%c) to %s\n",
               n_new, asl_labels[label], TRAINING_FILE);
    } else {
        printk("ERROR: fat32_write failed for %s\n", TRAINING_FILE);
    }
}

// -----------------------------------------------------------------------
// notmain: top-level entry point.
// -----------------------------------------------------------------------
void notmain(void) {
    // Large heap needed for FAT32 cluster cache, file buffers, model weights.
    kmalloc_init_mb(FAT32_HEAP_MB);

    // ----------------------------------------------------------------
    // Camera initialisation.
    // ----------------------------------------------------------------
    camera_pins_setup();
    camera_i2c_setup();
    camera_register_setup();
    caches_enable();
    printk("Camera ready.\n");

    // ----------------------------------------------------------------
    // SD card + FAT32 mount.
    // ----------------------------------------------------------------
    pi_sd_init();
    mbr_t *mbr = mbr_read();
    mbr_partition_ent_t part;
    memcpy(&part, mbr->part_tab1, sizeof(part));
    demand(mbr_part_is_fat32(part.part_type),
           "SD card partition 1 must be FAT32 (type 0x0B or 0x0C)");

    fat32_fs_t  fs   = fat32_mk(&part);
    pi_dirent_t root = fat32_get_root(&fs);
    printk("FAT32 mounted.\n");

    // ----------------------------------------------------------------
    // Model initialisation: load pretrained weights or random He-init.
    // ----------------------------------------------------------------
    asl_train_model_t model;
    pi_file_t *mf = fat32_read(&fs, &root, MODEL_FILE);
    if (mf && asl_train_load(&model, mf->data, (uint32_t)mf->n_data)) {
        printk("Loaded pretrained weights from %s (%u bytes).\n",
               MODEL_FILE, (unsigned)mf->n_data);
    } else {
        asl_train_random_init(&model, 0xC5140E42u);
        printk("No valid %s found — using random He-init weights.\n",
               MODEL_FILE);
    }

    // ----------------------------------------------------------------
    // Usage instructions.
    // ----------------------------------------------------------------
    printk("\n=== SignTuning ready ===\n");
    printk("At capture prompt:  Enter=capture  q=quit\n");
    printk("At label  prompt:   Enter=accept prediction\n");
    printk("                    A-Y  =correct label (J excluded)\n");
    printk("                    s    =skip (no training)\n\n");

    uint8_t img[784];

    // ----------------------------------------------------------------
    // Main loop.
    // ----------------------------------------------------------------
    while (1) {

        // ---- Wait for user to trigger a capture ----
        printk("Press Enter to capture (q=quit): ");
        int trigger = uart_get8();
        printk("%c\n", trigger);

        if (trigger == 'q' || trigger == 'Q') {
            printk("Exiting SignTuning.\n");
            break;
        }

        // ---- Capture one 28x28 greyscale frame ----
        printk("Capturing frame...\n");
        capture_28x28(img);
        printk("Capture done.\n");

        // ---- Inference: forward pass only (true_label = -1) ----
        asl_train_forward(&model, img, -1);
        int pred = asl_train_argmax();
        printk("Prediction: %c\n", asl_labels[pred]);

        // ---- Ask user to confirm or correct the label ----
        printk("Label (Enter=accept '%c', letter=correct, s=skip): ",
               asl_labels[pred]);
        int resp = uart_get8();
        printk("%c\n", resp);

        int true_label;
        if (resp == '\r' || resp == '\n' || resp == ' ') {
            // Accept the model's prediction as ground truth.
            true_label = pred;
        } else if (resp == 's' || resp == 'S') {
            printk("Skipping — no training for this sample.\n\n");
            continue;
        } else {
            true_label = char_to_label((char)resp);
            if (true_label < 0) {
                printk("'%c' is not a valid ASL static letter "
                       "(A-Y, J excluded). Skipping.\n\n", resp);
                continue;
            }
        }
        printk("Label confirmed: %c\n", asl_labels[true_label]);

        // ---- FAT32 write: persist image + label to SD card ----
        save_training_sample(&fs, &root, true_label, img);

        // ---- Online learning: one SGD step ----
        //
        // Step 1: forward pass to measure loss before the update (display).
        float loss_before = asl_train_forward(&model, img, true_label);

        // Step 2: zero gradients, then re-run forward to populate the
        //         activation caches that asl_backward() will read.
        //         (asl_zero_grad must NOT be called between the two forward
        //          calls — only before asl_backward, per CAMERA.md.)
        asl_zero_grad(&model);
        asl_train_forward(&model, img, true_label);

        // Step 3: backpropagation — accumulates gradients into model.g*.
        asl_backward(&model, true_label);

        // Step 4: SGD parameter update: param -= lr * grad.
        asl_sgd_step(&model, LEARNING_RATE);

        // Step 5: evaluate loss after the update to confirm improvement.
        float loss_after = asl_train_forward(&model, img, true_label);
        int   new_pred   = asl_train_argmax();

        printk_float("Loss: ", loss_before);
        printk_float(" -> ", loss_after);
        printk("\nPrediction after update: %c\n\n", asl_labels[new_pred]);
    }
}
