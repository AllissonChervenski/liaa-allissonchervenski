#include <stdio.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "driver/i2c.h"
#include "esp_log.h"
#include "esp_wifi.h"
#include "esp_now.h"
#include "esp_netif.h"
#include "esp_event.h"
#include "nvs_flash.h"

static const char *TAG = "prosthesis_rx";

/* I2C & PCA9685 configuration */
#define I2C_PORT          I2C_NUM_0
#define I2C_SDA_GPIO      8
#define I2C_SCL_GPIO      9
#define I2C_FREQ_HZ       100000
#define PCA9685_ADDR      0x40

#define PCA9685_MODE1     0x00
#define PCA9685_PRESCALE  0xFE
#define PCA9685_LED0_ON_L 0x06

/* Servo PWM ticks at 50 Hz (4096 ticks = 20 ms) */
#define SERVO_TICKS_OPEN    205   /* ~1.00 ms (~0 deg)  */
#define SERVO_TICKS_REST    260   /* ~1.27 ms (~45 deg neutral) */
#define SERVO_TICKS_CLOSE   380   /* ~1.85 ms (~150 deg) */

typedef struct __attribute__((packed)) {
    uint8_t  gesture; /* 0 = Repouso, 1 = Fechar, 2 = Abrir */
    uint32_t seq;
} semg_espnow_pkt_t;

static QueueHandle_t s_rx_queue = NULL;

static esp_err_t pca9685_write_reg(uint8_t reg, uint8_t val) {
    uint8_t buf[2] = { reg, val };
    return i2c_master_write_to_device(I2C_PORT, PCA9685_ADDR, buf, sizeof(buf), pdMS_TO_TICKS(50));
}

static esp_err_t pca9685_set_pwm(uint8_t ch, uint16_t on_ticks, uint16_t off_ticks) {
    uint8_t reg = (uint8_t)(PCA9685_LED0_ON_L + 4U * ch);
    uint8_t buf[5] = {
        reg,
        (uint8_t)(on_ticks & 0xFFU),
        (uint8_t)((on_ticks >> 8) & 0x0FU),
        (uint8_t)(off_ticks & 0xFFU),
        (uint8_t)((off_ticks >> 8) & 0x0FU)
    };
    return i2c_master_write_to_device(I2C_PORT, PCA9685_ADDR, buf, sizeof(buf), pdMS_TO_TICKS(50));
}

static esp_err_t pca9685_init(void) {
    i2c_config_t conf = {
        .mode = I2C_MODE_MASTER,
        .sda_io_num = I2C_SDA_GPIO,
        .scl_io_num = I2C_SCL_GPIO,
        .sda_pullup_en = GPIO_PULLUP_ENABLE,
        .scl_pullup_en = GPIO_PULLUP_ENABLE,
        .master.clk_speed = I2C_FREQ_HZ,
    };
    ESP_ERROR_CHECK(i2c_param_config(I2C_PORT, &conf));
    ESP_ERROR_CHECK(i2c_driver_install(I2C_PORT, conf.mode, 0, 0, 0));

    /* Sleep -> Set 50 Hz prescale (25 MHz / (4096 * 50) - 1 = 121) -> Wake + Auto-Increment */
    esp_err_t err = pca9685_write_reg(PCA9685_MODE1, 0x10);
    if (err != ESP_OK) {
        return err;
    }
    vTaskDelay(pdMS_TO_TICKS(5));
    ESP_ERROR_CHECK(pca9685_write_reg(PCA9685_PRESCALE, 121));
    ESP_ERROR_CHECK(pca9685_write_reg(PCA9685_MODE1, 0x20)); /* AI=1 */
    vTaskDelay(pdMS_TO_TICKS(5));
    ESP_ERROR_CHECK(pca9685_write_reg(PCA9685_MODE1, 0xA0)); /* RESTART + AI */
    return ESP_OK;
}

static void apply_fingers_gesture(uint8_t gesture) {
    uint16_t ticks = SERVO_TICKS_REST;
    const char *label = "REPOUSO";
    if (gesture == 1U) {
        ticks = SERVO_TICKS_CLOSE;
        label = "FECHAR";
    } else if (gesture == 2U) {
        ticks = SERVO_TICKS_OPEN;
        label = "ABRIR";
    }
    for (uint8_t ch = 0U; ch < 5U; ch++) {
        (void)pca9685_set_pwm(ch, 0U, ticks);
    }
    ESP_LOGI(TAG, "Gesto=%u (%s) -> PWM=%u ticks nos canais 0..4", (unsigned)gesture, label, (unsigned)ticks);
}

static void espnow_recv_cb(const esp_now_recv_info_t *info, const uint8_t *data, int len) {
    (void)info;
    if (data == NULL || len != (int)sizeof(semg_espnow_pkt_t)) {
        return;
    }
    semg_espnow_pkt_t pkt;
    memcpy(&pkt, data, sizeof(pkt));
    if (s_rx_queue != NULL) {
        (void)xQueueOverwrite(s_rx_queue, &pkt);
    }
}

static void init_espnow_rx(void) {
    ESP_ERROR_CHECK(nvs_flash_init());
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_channel(1, WIFI_SECOND_CHAN_NONE));
    ESP_ERROR_CHECK(esp_now_init());
    ESP_ERROR_CHECK(esp_now_register_recv_cb(espnow_recv_cb));

    uint8_t mac[6] = {0};
    ESP_ERROR_CHECK(esp_wifi_get_mac(WIFI_IF_STA, mac));
    ESP_LOGI(TAG, "ESP-NOW RX pronto (Canal 1) | MAC=%02x:%02x:%02x:%02x:%02x:%02x",
             mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]);
}

void app_main(void) {
    s_rx_queue = xQueueCreate(1, sizeof(semg_espnow_pkt_t));
    configASSERT(s_rx_queue != NULL);

    if (pca9685_init() == ESP_OK) {
        ESP_LOGI(TAG, "PCA9685 Encontrado em SDA=GPIO%d SCL=GPIO%d! Inicializando PWM 50Hz...",
                 I2C_SDA_GPIO, I2C_SCL_GPIO);
        apply_fingers_gesture(2U); /* Abrir no boot */
        vTaskDelay(pdMS_TO_TICKS(400));
        apply_fingers_gesture(0U); /* Repouso neutro */
    } else {
        ESP_LOGE(TAG, "PCA9685 NAO encontrado no barramento I2C!");
    }

    init_espnow_rx();

    semg_espnow_pkt_t pkt;
    uint8_t last_gesture = 255U;
    while (1) {
        if (xQueueReceive(s_rx_queue, &pkt, portMAX_DELAY) == pdTRUE) {
            if (pkt.gesture != last_gesture) {
                last_gesture = pkt.gesture;
                apply_fingers_gesture(pkt.gesture);
            }
        }
    }
}
