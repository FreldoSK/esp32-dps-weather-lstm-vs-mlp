// DPS sensor node (ESP32-S3): replays the SOLETE TEST split, runs the int8 LSTM (with clock) per
// variable every data hour and publishes a measurement over MQTT only when the shared prediction is
// off by more than eps. Mirrors dps_live.Sensor in Python; the server is dps_server.py.
//
// The shared history buffer is kept in the model's int8 input domain and every float<->int8 step
// uses lookup tables from export_firmware.py, so this node and the server stay bit-identical.
#include <cmath>
#include <cstdio>
#include <cstring>

#include "esp_event.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/task.h"
#include "mqtt_client.h"
#include "nvs_flash.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

#include "dps_data.h"

static const char *TAG = "dps";
#if defined(CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN) && CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN
#define ESP_NN_ON 1
#else
#define ESP_NN_ON 0
#endif
static constexpr int kArena = CONFIG_DPS_ARENA_KB * 1024;

static EventGroupHandle_t s_ev;
static constexpr EventBits_t WIFI_OK = BIT0, MQTT_OK = BIT1;
static esp_mqtt_client_handle_t s_mqtt;

// ---------------------------------------------------------------- network
static void wifi_handler(void *, esp_event_base_t base, int32_t id, void *data) {
  if (base == WIFI_EVENT && (id == WIFI_EVENT_STA_START || id == WIFI_EVENT_STA_DISCONNECTED)) {
    xEventGroupClearBits(s_ev, WIFI_OK);
    esp_wifi_connect();
  } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
    auto *e = static_cast<ip_event_got_ip_t *>(data);
    ESP_LOGI(TAG, "WiFi up, ip " IPSTR, IP2STR(&e->ip_info.ip));
    xEventGroupSetBits(s_ev, WIFI_OK);
  }
}

static void wifi_start() {
  ESP_ERROR_CHECK(esp_netif_init());
  ESP_ERROR_CHECK(esp_event_loop_create_default());
  esp_netif_create_default_wifi_sta();
  wifi_init_config_t init = WIFI_INIT_CONFIG_DEFAULT();
  ESP_ERROR_CHECK(esp_wifi_init(&init));
  ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, wifi_handler, nullptr));
  ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, wifi_handler, nullptr));
  wifi_config_t cfg = {};
  strlcpy(reinterpret_cast<char *>(cfg.sta.ssid), CONFIG_DPS_WIFI_SSID, sizeof(cfg.sta.ssid));
  strlcpy(reinterpret_cast<char *>(cfg.sta.password), CONFIG_DPS_WIFI_PASSWORD, sizeof(cfg.sta.password));
  ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
  ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &cfg));
  ESP_ERROR_CHECK(esp_wifi_start());
}

static void mqtt_handler(void *, esp_event_base_t, int32_t id, void *) {
  if (id == MQTT_EVENT_CONNECTED) {
    ESP_LOGI(TAG, "MQTT connected to %s", CONFIG_DPS_BROKER_URI);
    xEventGroupSetBits(s_ev, MQTT_OK);
  } else if (id == MQTT_EVENT_DISCONNECTED) {
    ESP_LOGW(TAG, "MQTT disconnected");
    xEventGroupClearBits(s_ev, MQTT_OK);
  }
}

static void mqtt_start() {
  esp_mqtt_client_config_t cfg = {};
  cfg.broker.address.uri = CONFIG_DPS_BROKER_URI;
  cfg.credentials.client_id = "dps-" CONFIG_DPS_NODE;
  s_mqtt = esp_mqtt_client_init(&cfg);
  esp_mqtt_client_register_event(s_mqtt, MQTT_EVENT_ANY, mqtt_handler, nullptr);
  ESP_ERROR_CHECK(esp_mqtt_client_start(s_mqtt));
}

static void publish(const char *sub, const char *json) {
  char topic[64];
  snprintf(topic, sizeof(topic), "dps/" CONFIG_DPS_NODE "/%s", sub);
  xEventGroupWaitBits(s_ev, MQTT_OK, pdFALSE, pdTRUE, portMAX_DELAY);  // QoS 1: outbox resends if lost
  esp_mqtt_client_publish(s_mqtt, topic, json, 0, 1, 0);
}

// ---------------------------------------------------------------- DPS
static uint32_t crc32(const int8_t *p, int n) {  // == zlib.crc32
  uint32_t c = 0xFFFFFFFFu;
  for (int i = 0; i < n; i++) {
    c ^= static_cast<uint8_t>(p[i]);
    for (int b = 0; b < 8; b++) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
  }
  return ~c;
}

static int8_t clamp8(float x) { return static_cast<int8_t>(fminf(fmaxf(x, -128.f), 127.f)); }

struct Var {
  const dps_var_t *d;
  tflite::MicroInterpreter *it;
  int8_t buf[DPS_N];
  int tx;
  int64_t inf_us_sum, inf_us_max;
};

static Var s_var[DPS_NVAR];

// Run the model on one int8 window q[DPS_L][DPS_NF]; returns output h (int8 domain), optionally all outputs.
static int run_model(Var &v, const int8_t *q, int8_t *all_out = nullptr) {
  const dps_var_t *d = v.d;
  TfLiteTensor *in = v.it->input(0);
  for (int i = 0; i < DPS_L * DPS_NF; i++) {
    if (in->type == kTfLiteInt8) in->data.int8[i] = q[i];
    else in->data.f[i] = static_cast<float>(q[i] - d->zi) * d->si;  // exact -> QUANTIZE gives q
  }
  int64_t t = esp_timer_get_time();
  v.it->Reset();  // reset the LSTM h/c variable tensors (kept between invokes otherwise)
  if (v.it->Invoke() != kTfLiteOk) ESP_LOGE(TAG, "%s: Invoke failed", d->name);
  t = esp_timer_get_time() - t;
  v.inf_us_sum += t;
  if (t > v.inf_us_max) v.inf_us_max = t;
  TfLiteTensor *out = v.it->output(0);
  auto get = [&](int i) -> int8_t {
    if (out->type == kTfLiteInt8) return out->data.int8[i];
    return clamp8(roundf(out->data.f[i] / d->so) + d->zo);
  };
  if (all_out)
    for (int i = 0; i < DPS_NOUT; i++) all_out[i] = get(i);
  return get(0);
}

// h = 1 prediction for replay hour k from buffer buf (hours k-L .. k-1) + time features.
static int predict(Var &v, const int8_t *buf, int k) {
  const dps_var_t *d = v.d;
  int8_t q[DPS_L * DPS_NF];
  for (int j = 0; j < DPS_L; j++) {
    int i = k - DPS_L + j;
    int8_t *r = &q[j * DPS_NF];
    r[0] = buf[i];
    r[1] = d->qh[2 * dps_hour[i]];
    r[2] = d->qh[2 * dps_hour[i] + 1];
    r[3] = d->qd[2 * dps_doy[i]];
    r[4] = d->qd[2 * dps_doy[i] + 1];
  }
  return run_model(v, q);
}

// Golden-vector check: TFLite Micro on this chip must give exactly the int8 outputs that the server's
// numpy port (tflm_int8.py) computed in export_firmware.py, otherwise sensor and server would diverge.
// Part 1: DPS_NTEST windows x all DPS_NOUT outputs. Part 2: every replay hour (h = 1 output) on the
// Python sensor's buffer trajectory, which is exactly the set of windows the replay will see when the
// two agree -- a rare 1-LSB kernel difference cannot hide there.
static bool self_test() {
  bool all_ok = true;
  char sub[32], msg[256];
  for (auto &v : s_var) {
    const dps_var_t *d = v.d;
    int bad_win = 0, bad_val = 0, first_bad = -1;
    int8_t out[DPS_NOUT];
    for (int w = 0; w < DPS_NTEST; w++) {
      run_model(v, &d->test_in[w * DPS_L * DPS_NF], out);
      int nb = 0;
      for (int i = 0; i < DPS_NOUT; i++) nb += out[i] != d->test_out[w * DPS_NOUT + i];
      if (nb && first_bad < 0) {
        first_bad = w;
        ESP_LOGW(TAG, "%s self-test window %d: out[0] %d expected %d", d->name, w, out[0], d->test_out[w * DPS_NOUT]);
      }
      bad_win += nb > 0;
      bad_val += nb;
    }
    int rp_bad = 0, rp_first = -1, rp_got = 0, rp_exp = 0;
    for (int k = DPS_L; k < DPS_N; k++) {
      int qo = predict(v, d->rp_buf, k);
      if (qo != d->rp_qo[k]) {
        if (rp_first < 0) rp_first = k, rp_got = qo, rp_exp = d->rp_qo[k];
        if (rp_bad < 5) ESP_LOGW(TAG, "%s replay self-test hour %d: got %d expected %d", d->name, k, qo, d->rp_qo[k]);
        rp_bad++;
      }
    }
    const int rp_n = DPS_N - DPS_L;
    double st_mean = static_cast<double>(v.inf_us_sum) / (DPS_NTEST + rp_n);
    long long st_max = v.inf_us_max;
    v.inf_us_sum = v.inf_us_max = 0;
    all_ok &= bad_win == 0 && rp_bad == 0;
    if (bad_win || rp_bad)
      ESP_LOGE(TAG, "%-4s self-test FAILED: golden %d / %d windows (%d / %d values), replay %d / %d hours differ",
               d->name, bad_win, DPS_NTEST, bad_val, DPS_NTEST * DPS_NOUT, rp_bad, rp_n);
    else
      ESP_LOGI(TAG, "%-4s self-test OK: %d windows x %d outputs + %d replay hours bit-exact with tflm_int8.py "
               "(inference mean %.0f us, max %lld us)", d->name, DPS_NTEST, DPS_NOUT, rp_n, st_mean, st_max);
    snprintf(sub, sizeof(sub), "%s/selftest", d->name);
    snprintf(msg, sizeof(msg),
             "{\"windows\":%d,\"outputs\":%d,\"bad_windows\":%d,\"bad_values\":%d,\"first_bad\":%d,"
             "\"rp_hours\":%d,\"rp_bad\":%d,\"rp_first\":%d,\"rp_got\":%d,\"rp_exp\":%d,\"esp_nn\":%d}",
             DPS_NTEST, DPS_NOUT, bad_win, bad_val, first_bad, rp_n, rp_bad, rp_first, rp_got, rp_exp, ESP_NN_ON);
    publish(sub, msg);
  }
  return all_ok;
}

static void setup_models() {
  static tflite::MicroMutableOpResolver<5> resolver;
  resolver.AddQuantize();
  resolver.AddDequantize();
  resolver.AddFullyConnected();
  resolver.AddStridedSlice();
  resolver.AddUnidirectionalSequenceLSTM();
  for (int i = 0; i < DPS_NVAR; i++) {
    Var &v = s_var[i];
    v.d = &dps_vars[i];
    auto *arena = static_cast<uint8_t *>(heap_caps_aligned_alloc(16, kArena, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    v.it = new tflite::MicroInterpreter(tflite::GetModel(v.d->model), resolver, arena, kArena);
    if (!arena || v.it->AllocateTensors() != kTfLiteOk) {
      ESP_LOGE(TAG, "%s: AllocateTensors failed, raise DPS_ARENA_KB", v.d->name);
      abort();
    }
    ESP_LOGI(TAG, "%-4s seed %d  model %u B  arena used %u B  in %s", v.d->name, v.d->seed, v.d->model_len,
             (unsigned)v.it->arena_used_bytes(), v.it->input(0)->type == kTfLiteInt8 ? "int8" : "float");
  }
}

static void replay() {
  const double eps = CONFIG_DPS_EPS_PCT / 100.0;
  char msg[256];
  int n = snprintf(msg, sizeof(msg), "{\"t0\":%d,\"n\":%d,\"eps\":%.4f,\"hour_ms\":%d,\"vars\":[", DPS_T0, DPS_N, eps,
                   CONFIG_DPS_HOUR_MS);
  for (int i = 0; i < DPS_NVAR; i++) n += snprintf(msg + n, sizeof(msg) - n, "%s\"%s\"", i ? "," : "", dps_vars[i].name);
  n += snprintf(msg + n, sizeof(msg) - n, "],\"seeds\":{");
  for (int i = 0; i < DPS_NVAR; i++)
    n += snprintf(msg + n, sizeof(msg) - n, "%s\"%s\":%d", i ? "," : "", dps_vars[i].name, dps_vars[i].seed);
  snprintf(msg + n, sizeof(msg) - n, "}}");
  publish("start", msg);
  if (!self_test()) ESP_LOGE(TAG, "TFLM differs from tflm_int8.py -> expect CRC mismatches on the server");
  ESP_LOGI(TAG, "replay %d h from %s, eps %d %%, %d ms per hour", DPS_N, dps_t0_iso, CONFIG_DPS_EPS_PCT,
           CONFIG_DPS_HOUR_MS);

  char sub[32];
  TickType_t wake = xTaskGetTickCount();
  for (int k = 0; k < DPS_N; k++) {
    for (auto &v : s_var) {
      const dps_var_t *d = v.d;
      bool send = true;
      if (k >= DPS_L) {
        int qo = predict(v, v.buf, k);
        // float64 with the exported value table, same operations as dps_live.Sensor -> identical decision
        if (fabs(static_cast<double>(d->y[k]) - d->val[qo + 128]) <= eps * d->scale) {
          v.buf[k] = d->out2in[qo + 128];
          send = false;
        }
      }
      if (send) {
        v.buf[k] = d->qz[k];
        if (k >= DPS_L) v.tx++;
        snprintf(sub, sizeof(sub), "%s/tx", d->name);
        snprintf(msg, sizeof(msg), "{\"t\":%d,\"y\":%.5f,\"q\":%d}", DPS_T0 + k, d->y[k], d->qz[k]);
        publish(sub, msg);
      }
      if (CONFIG_DPS_SYNC_HOURS && k >= DPS_L - 1 && (k + 1) % CONFIG_DPS_SYNC_HOURS == 0) {
        snprintf(sub, sizeof(sub), "%s/sync", d->name);
        int m = snprintf(msg, sizeof(msg), "{\"t\":%d,\"crc\":%lu,\"buf\":[", DPS_T0 + k,
                         (unsigned long)crc32(&v.buf[k - DPS_L + 1], DPS_L));
        for (int j = k - DPS_L + 1; j <= k; j++)   // diagnostics: the buffer itself, not only its CRC
          m += snprintf(msg + m, sizeof(msg) - m, "%s%d", j > k - DPS_L + 1 ? "," : "", v.buf[j]);
        snprintf(msg + m, sizeof(msg) - m, "]}");
        publish(sub, msg);
      }
    }
    vTaskDelayUntil(&wake, pdMS_TO_TICKS(CONFIG_DPS_HOUR_MS) > 0 ? pdMS_TO_TICKS(CONFIG_DPS_HOUR_MS) : 1);
  }

  const int hours = DPS_N - DPS_L;
  for (auto &v : s_var) {
    double mean = static_cast<double>(v.inf_us_sum) / hours;
    ESP_LOGI(TAG, "%-4s tx %d / %d (%.1f %%)  inference mean %.0f us, max %lld us", v.d->name, v.tx, hours,
             100.0 * v.tx / hours, mean, (long long)v.inf_us_max);
    snprintf(sub, sizeof(sub), "%s/stats", v.d->name);
    snprintf(msg, sizeof(msg), "{\"tx\":%d,\"hours\":%d,\"inf_us_mean\":%.1f,\"inf_us_max\":%lld,\"arena\":%u}", v.tx,
             hours, mean, (long long)v.inf_us_max, (unsigned)v.it->arena_used_bytes());
    publish(sub, msg);
  }
  snprintf(msg, sizeof(msg), "{\"t\":%d}", DPS_T0 + DPS_N - 1);
  publish("end", msg);
}

void dps_bench();  // bench.cc (CONFIG_DPS_BENCH)

extern "C" void app_main() {
#if CONFIG_DPS_BENCH
  dps_bench();
  return;
#endif
  esp_err_t err = nvs_flash_init();
  if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
    ESP_ERROR_CHECK(nvs_flash_erase());
    err = nvs_flash_init();
  }
  ESP_ERROR_CHECK(err);
  s_ev = xEventGroupCreate();
  setup_models();
  wifi_start();
  xEventGroupWaitBits(s_ev, WIFI_OK, pdFALSE, pdTRUE, portMAX_DELAY);
  mqtt_start();
  replay();
  ESP_LOGI(TAG, "replay done");
  for (;;) vTaskDelay(portMAX_DELAY);
}
