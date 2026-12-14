// On-device benchmark (CONFIG_DPS_BENCH=y): everything the chapter reports for the ESP32-S3, measured on the chip.
//
// Phase 1 (after reset, no network): for every variable and both architectures (int8 LSTM, int8 MLP) the
// replay of the SOLETE TEST split through hourly and anchored DPS (+ int8 CNN-LSTM, checked against the TFLite
// interpreter) at every eps, then the node scenarios
// (4 / 5 variables; hourly, independent, piggyback). Every count and a CRC-32 of every int8 model output
// used are compared with long_horizon.py (bit-exact TFLM port) -> the chip runs exactly the evaluated
// algorithm. Measured: inference latency, interpreter init (AllocateTensors), arena, heap, compute time.
//
// Phase 2 (deep-sleep cycles): wake-up time from deep sleep (RTC time across the sleep), awake time of a
// silent hour (compare with the stored plan only) and of a re-plan hour (TFLM init + 4 inferences), and,
// with CONFIG_DPS_BENCH_WIFI, the time to send one MQTT message from deep sleep (Wi-Fi association + DHCP +
// MQTT CONNECT + PUBLISH QoS 1 until PUBACK). Results are kept in RTC memory and printed after the last
// cycle (USB re-enumerates on every deep sleep).
//
// All results are printed as lines "BENCH {json}" (parsed by bench_capture.py).
#include "sdkconfig.h"
#if CONFIG_DPS_BENCH
#include <sys/time.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>

#include "esp_event.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_sleep.h"
#include "esp_system.h"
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

#include "dps_bench.h"
#include "dps_data.h"

static const char *TAG = "bench";
static constexpr int kArena = 16 * 1024;
static constexpr int kSleepUs = 1000000;
static constexpr int kCycSilent = 4, kCycReplan = 4;
#if CONFIG_DPS_BENCH_WIFI
static constexpr int kCycWifi = CONFIG_DPS_BENCH_WIFI_CYCLES;
#else
static constexpr int kCycWifi = 0;
#endif
static constexpr int kCyc = kCycSilent + kCycReplan + kCycWifi;
static const int kNode4[4] = {0, 1, 2, 4};  // temp, hum, pres, ghi (dps_vars order), LSTM

static tflite::MicroMutableOpResolver<8> s_res;

static void add_ops() {
  s_res.AddQuantize();
  s_res.AddDequantize();
  s_res.AddFullyConnected();
  s_res.AddStridedSlice();
  s_res.AddUnidirectionalSequenceLSTM();
  s_res.AddConv2D();  // CNN-LSTM front end (Conv1D -> PAD + RESHAPE + CONV_2D in TFLite)
  s_res.AddPad();
  s_res.AddReshape();
}

static uint32_t crc_upd(uint32_t crc, const int8_t *p, int n) {  // == zlib.crc32(bytes, crc)
  uint32_t c = ~crc;
  for (int i = 0; i < n; i++) {
    c ^= static_cast<uint8_t>(p[i]);
    for (int b = 0; b < 8; b++) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
  }
  return ~c;
}

static int64_t now_rtc_us() {  // system time, kept by the RTC timer through deep sleep
  timeval tv;
  gettimeofday(&tv, nullptr);
  return static_cast<int64_t>(tv.tv_sec) * 1000000 + tv.tv_usec;
}

static int8_t clamp8(float x) { return static_cast<int8_t>(fminf(fmaxf(x, -128.f), 127.f)); }

struct BM {
  const bench_model_t *m;
  const dps_var_t *d;
  tflite::MicroInterpreter *it;
  int64_t n, sum, max, min;
};
static BM s_bm[BN_NMODEL];

static void window(const BM &b, const int8_t *buf, int k, int8_t *q) {
  for (int j = 0; j < DPS_L; j++) {
    int i = k - DPS_L + j;
    int8_t *r = &q[j * DPS_NF];
    r[0] = buf[i];
    r[1] = b.m->qh[2 * dps_hour[i]];
    r[2] = b.m->qh[2 * dps_hour[i] + 1];
    r[3] = b.m->qd[2 * dps_doy[i]];
    r[4] = b.m->qd[2 * dps_doy[i] + 1];
  }
}

static void invoke(tflite::MicroInterpreter *it, const bench_model_t *m, const int8_t *q, int8_t *out, int64_t *dt) {
  TfLiteTensor *in = it->input(0);
  for (int i = 0; i < DPS_L * DPS_NF; i++) {
    if (in->type == kTfLiteInt8) in->data.int8[i] = q[i];
    else in->data.f[i] = static_cast<float>(q[i] - m->zi) * m->si;
  }
  int64_t t = esp_timer_get_time();
  it->Reset();
  if (it->Invoke() != kTfLiteOk) ESP_LOGE(TAG, "Invoke failed");
  t = esp_timer_get_time() - t;
  if (dt) *dt = t;
  TfLiteTensor *o = it->output(0);
  for (int i = 0; i < DPS_NOUT; i++)
    out[i] = o->type == kTfLiteInt8 ? o->data.int8[i] : clamp8(roundf(o->data.f[i] / m->so) + m->zo);
}

static void run(BM &b, const int8_t *q, int8_t *out) {
  int64_t t;
  invoke(b.it, b.m, q, out, &t);
  b.n++;
  b.sum += t;
  if (t > b.max) b.max = t;
  if (t < b.min) b.min = t;
}

// ---------------------------------------------------------------- phase 1: replay benchmarks
struct Res {
  int tx, inf;
  uint32_t crc;
  int64_t us;
};

static Res run_dps(BM &b, int ei, int mode) {
  static int8_t buf[DPS_N];
  const bench_model_t *m = b.m;
  memcpy(buf, m->qz, DPS_N);
  const double thr = bench_eps_pct[ei] / 100.0 * b.d->scale;
  int8_t plan[DPS_NOUT], q[DPS_L * DPS_NF];
  bool have = false;
  int kk = 0;
  Res r{};
  int64_t t0 = esp_timer_get_time();
  for (int k = DPS_L; k < DPS_N; k++) {
    if (mode == 0 || !have || kk == DPS_NOUT) {
      window(b, buf, k, q);
      run(b, q, plan);
      have = true;
      kk = 0;
      r.inf++;
      r.crc = crc_upd(r.crc, plan, mode == 0 ? 1 : DPS_NOUT);
    }
    double e = fabs(static_cast<double>(b.d->y[k]) - m->val[plan[kk] + 128]);
    if (e <= thr) {
      buf[k] = m->out2in[plan[kk] + 128];
      kk++;
    } else {
      r.tx++;
      buf[k] = m->qz[k];
      have = false;
    }
  }
  r.us = esp_timer_get_time() - t0;
  return r;
}

static void run_node(const bench_node_t &nd, int &packets, int &values, int &inf, int64_t &us) {
  static int8_t bufs[5][DPS_N];
  int8_t plans[5][DPS_NOUT], q[DPS_L * DPS_NF];
  bool have[5] = {};
  int kk[5] = {};
  double thr[5];
  for (int j = 0; j < nd.nvar; j++) {
    memcpy(bufs[j], bench_models[nd.mi[j]].qz, DPS_N);
    thr[j] = bench_eps_pct[nd.eps_i] / 100.0 * s_bm[nd.mi[j]].d->scale;
  }
  packets = values = inf = 0;
  int64_t t0 = esp_timer_get_time();
  for (int k = DPS_L; k < DPS_N; k++) {
    bool out[5], any = false;
    for (int j = 0; j < nd.nvar; j++) {
      BM &b = s_bm[nd.mi[j]];
      if (nd.mode == 0 || !have[j] || kk[j] == DPS_NOUT) {
        window(b, bufs[j], k, q);
        run(b, q, plans[j]);
        have[j] = true;
        kk[j] = 0;
        inf++;
      }
      out[j] = fabs(static_cast<double>(b.d->y[k]) - b.m->val[plans[j][kk[j]] + 128]) > thr[j];
      any |= out[j];
    }
    bool all = nd.mode == 2 && any;
    int v = 0;
    for (int j = 0; j < nd.nvar; j++) {
      const bench_model_t *m = s_bm[nd.mi[j]].m;
      if (out[j] || all) {
        bufs[j][k] = m->qz[k];
        have[j] = false;
        v++;
      } else {
        bufs[j][k] = m->out2in[plans[j][kk[j]] + 128];
        kk[j]++;
      }
    }
    values += v;
    packets += v > 0;
  }
  us = esp_timer_get_time() - t0;
}

static int64_t init_time_us(const bench_model_t *m, uint8_t *arena, size_t *used) {
  alignas(tflite::MicroInterpreter) static uint8_t mem[sizeof(tflite::MicroInterpreter)];
  int64_t t = esp_timer_get_time();
  auto *it = new (mem) tflite::MicroInterpreter(tflite::GetModel(m->model), s_res, arena, kArena);
  bool ok = it->AllocateTensors() == kTfLiteOk;
  t = esp_timer_get_time() - t;
  if (used) *used = it->arena_used_bytes();
  it->~MicroInterpreter();
  return ok ? t : -1;
}

static void phase1() {
  add_ops();
  size_t heap0 = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
  printf("BENCH {\"type\":\"info\",\"cpu_mhz\":%d,\"esp_nn\":%d,\"replay_hours\":%d,\"heap_internal_free\":%u}\n",
         CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ,
#if defined(CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN) && CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN
         1,
#else
         0,
#endif
         DPS_N - DPS_L, (unsigned)heap0);
  uint8_t *scratch = static_cast<uint8_t *>(heap_caps_aligned_alloc(16, kArena, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
  for (int i = 0; i < BN_NMODEL; i++) {
    BM &b = s_bm[i];
    b.m = &bench_models[i];
    b.d = &dps_vars[b.m->vi];
    b.min = INT64_MAX;
    // interpreter construction + AllocateTensors, as after every wake-up from deep sleep
    int64_t tmin = INT64_MAX, tsum = 0;
    size_t used = 0;
    for (int r = 0; r < 20; r++) {
      int64_t t = init_time_us(b.m, scratch, &used);
      tsum += t;
      if (t < tmin) tmin = t;
    }
    size_t h0 = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    auto *arena = static_cast<uint8_t *>(heap_caps_aligned_alloc(16, kArena, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    b.it = new tflite::MicroInterpreter(tflite::GetModel(b.m->model), s_res, arena, kArena);
    if (!arena || b.it->AllocateTensors() != kTfLiteOk) {
      ESP_LOGE(TAG, "AllocateTensors failed");
      abort();
    }
    size_t h1 = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    printf("BENCH {\"type\":\"model\",\"var\":\"%s\",\"kind\":\"%s\",\"seed\":%d,\"model_bytes\":%u,\"arena_used\":%u,"
           "\"init_us_mean\":%.1f,\"init_us_min\":%lld,\"heap_per_model\":%u}\n",
           b.d->name, b.m->kind, b.m->seed, b.m->model_len, (unsigned)b.it->arena_used_bytes(), tsum / 20.0,
           (long long)tmin, (unsigned)(h0 - h1));
  }
  heap_caps_free(scratch);

  int ok_all = 1;
  for (int i = 0; i < BN_NMODEL; i++) {
    BM &b = s_bm[i];
    for (int ei = 0; ei < BN_NEPS; ei++)
      for (int mode = 0; mode < BN_NMODE; mode++) {
        int64_t n0 = b.n, s0 = b.sum;
        Res r = run_dps(b, ei, mode);
        int ok = r.tx == b.m->exp_tx[ei][mode] && r.inf == b.m->exp_inf[ei][mode] && r.crc == b.m->exp_crc[ei][mode];
        ok_all &= ok;
        printf("BENCH {\"type\":\"dps\",\"var\":\"%s\",\"kind\":\"%s\",\"eps_pct\":%d,\"mode\":\"%s\",\"hours\":%d,"
               "\"tx\":%d,\"inf\":%d,\"crc\":%lu,\"exp_tx\":%d,\"exp_inf\":%d,\"exp_crc\":%lu,\"match\":%d,"
               "\"total_us\":%lld,\"inf_us_sum\":%lld}\n",
               b.d->name, b.m->kind, bench_eps_pct[ei], mode ? "anchored" : "hourly", DPS_N - DPS_L, r.tx, r.inf,
               (unsigned long)r.crc, b.m->exp_tx[ei][mode], b.m->exp_inf[ei][mode],
               (unsigned long)b.m->exp_crc[ei][mode], ok, (long long)r.us, (long long)(b.sum - s0));
        (void)n0;
      }
  }
  for (int i = 0; i < BN_NNODE; i++) {
    const bench_node_t &nd = bench_nodes[i];
    int p, v, inf;
    int64_t us;
    run_node(nd, p, v, inf, us);
    int ok = p == nd.exp_packets && v == nd.exp_values && inf == nd.exp_inf;
    ok_all &= ok;
    static const char *modes[] = {"hourly", "independent", "piggyback"};
    printf("BENCH {\"type\":\"node\",\"node\":\"%s\",\"kind\":\"%s\",\"eps_pct\":%d,\"mode\":\"%s\",\"hours\":%d,"
           "\"packets\":%d,\"values\":%d,\"inf\":%d,\"exp_packets\":%d,\"exp_values\":%d,\"exp_inf\":%d,\"match\":%d,"
           "\"total_us\":%lld}\n",
           nd.name, nd.kind, bench_eps_pct[nd.eps_i], modes[nd.mode], DPS_N - DPS_L, p, v, inf, nd.exp_packets,
           nd.exp_values, nd.exp_inf, ok, (long long)us);
  }
  for (int i = 0; i < BN_NMODEL; i++) {
    BM &b = s_bm[i];
    printf("BENCH {\"type\":\"latency\",\"var\":\"%s\",\"kind\":\"%s\",\"n\":%lld,\"mean_us\":%.1f,\"min_us\":%lld,"
           "\"max_us\":%lld}\n",
           b.d->name, b.m->kind, (long long)b.n, (double)b.sum / b.n, (long long)b.min, (long long)b.max);
  }
  printf("BENCH {\"type\":\"phase1_done\",\"all_match\":%d,\"heap_internal_free\":%u,\"heap_internal_min\":%u}\n", ok_all,
         (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
         (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL));
}

// ---------------------------------------------------------------- phase 2: deep-sleep cycles
RTC_DATA_ATTR static int rtc_cyc = -1;
RTC_DATA_ATTR static int64_t rtc_t_sleep;
RTC_DATA_ATTR static int32_t rtc_boot[kCyc], rtc_work[kCyc], rtc_ip[kCyc], rtc_conn[kCyc], rtc_pub[kCyc], rtc_reason[kCyc];
static volatile int32_t s_reason = 0;  // last WIFI_EVENT_STA_DISCONNECTED reason
RTC_DATA_ATTR static int8_t rtc_hist[4][DPS_L], rtc_plan[4][DPS_NOUT];
RTC_DATA_ATTR static int32_t rtc_fast[kCyc];          // 1 = Wi-Fi cycle with fast reconnect
// learned in a normal (DHCP) Wi-Fi cycle, reused by the fast cycles
RTC_DATA_ATTR static bool rtc_have_ap = false;
RTC_DATA_ATTR static esp_netif_ip_info_t rtc_ipinfo;
RTC_DATA_ATTR static esp_netif_dns_info_t rtc_dns;
RTC_DATA_ATTR static uint8_t rtc_bssid[6], rtc_chan;

static EventGroupHandle_t s_ev;
static constexpr EventBits_t B_IP = BIT0, B_CONN = BIT1, B_PUB = BIT2;

static bool s_fast = false;

static void on_event(void *, esp_event_base_t base, int32_t id, void *data) {
  if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED)
    s_reason = static_cast<wifi_event_sta_disconnected_t *>(data)->reason;
  if (s_fast && base == WIFI_EVENT && id == WIFI_EVENT_STA_CONNECTED) xEventGroupSetBits(s_ev, B_IP);  // static IP
  if (base == WIFI_EVENT && (id == WIFI_EVENT_STA_START || id == WIFI_EVENT_STA_DISCONNECTED)) esp_wifi_connect();
  else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) xEventGroupSetBits(s_ev, B_IP);
}

static void on_mqtt(void *, esp_event_base_t, int32_t id, void *) {
  if (id == MQTT_EVENT_CONNECTED) xEventGroupSetBits(s_ev, B_CONN);
  else if (id == MQTT_EVENT_PUBLISHED) xEventGroupSetBits(s_ev, B_PUB);
}

// One DPS message from deep sleep: -> times [us] from the start of Wi-Fi init to IP, MQTT CONNACK, PUBACK (-1 = timeout)
// fast: static IP + stored channel/BSSID + binary payload (needs a previous normal cycle, see DPS_BENCH_WIFI_FAST)
static void wifi_message(int32_t &t_ip, int32_t &t_conn, int32_t &t_pub, bool fast) {
  s_fast = fast = fast && rtc_have_ap;
  t_ip = t_conn = t_pub = -1;
  int64_t t0 = esp_timer_get_time();
  esp_err_t err = nvs_flash_init();
  if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
    nvs_flash_erase();
    nvs_flash_init();
  }
  s_ev = xEventGroupCreate();
  esp_netif_init();
  esp_event_loop_create_default();
  esp_netif_t *sta = esp_netif_create_default_wifi_sta();
  if (fast) {
    esp_netif_dhcpc_stop(sta);
    esp_netif_set_ip_info(sta, &rtc_ipinfo);
    esp_netif_set_dns_info(sta, ESP_NETIF_DNS_MAIN, &rtc_dns);
  }
  wifi_init_config_t init = WIFI_INIT_CONFIG_DEFAULT();
  esp_wifi_init(&init);
  esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, on_event, nullptr);
  esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, on_event, nullptr);
  wifi_config_t cfg = {};
  strlcpy(reinterpret_cast<char *>(cfg.sta.ssid), CONFIG_DPS_WIFI_SSID, sizeof(cfg.sta.ssid));
  strlcpy(reinterpret_cast<char *>(cfg.sta.password), CONFIG_DPS_WIFI_PASSWORD, sizeof(cfg.sta.password));
  if (fast) {
    cfg.sta.channel = rtc_chan;
    cfg.sta.bssid_set = true;
    memcpy(cfg.sta.bssid, rtc_bssid, 6);
    cfg.sta.scan_method = WIFI_FAST_SCAN;
  }
  esp_wifi_set_mode(WIFI_MODE_STA);
  esp_wifi_set_config(WIFI_IF_STA, &cfg);
  esp_wifi_start();
  if (!(xEventGroupWaitBits(s_ev, B_IP, pdFALSE, pdTRUE, pdMS_TO_TICKS(20000)) & B_IP)) goto done;
  t_ip = esp_timer_get_time() - t0;
  if (!fast) {  // remember the lease and the AP for the fast cycles
    wifi_ap_record_t ap;
    if (esp_netif_get_ip_info(sta, &rtc_ipinfo) == ESP_OK && esp_netif_get_dns_info(sta, ESP_NETIF_DNS_MAIN, &rtc_dns) == ESP_OK &&
        esp_wifi_sta_get_ap_info(&ap) == ESP_OK) {
      memcpy(rtc_bssid, ap.bssid, 6);
      rtc_chan = ap.primary;
      rtc_have_ap = true;
    }
  }
  {
    esp_mqtt_client_config_t mc = {};
    mc.broker.address.uri = CONFIG_DPS_BROKER_URI;
    mc.credentials.client_id = "dps-bench-" CONFIG_DPS_NODE;
    esp_mqtt_client_handle_t cli = esp_mqtt_client_init(&mc);
    esp_mqtt_client_register_event(cli, MQTT_EVENT_ANY, on_mqtt, nullptr);
    esp_mqtt_client_start(cli);
    if (xEventGroupWaitBits(s_ev, B_CONN, pdFALSE, pdTRUE, pdMS_TO_TICKS(15000)) & B_CONN) {
      t_conn = esp_timer_get_time() - t0;
      if (fast) {
        static const char bin[5] = {0x0f, 1, 2, 3, 4};  // mask of the variables in the packet + 4 x int8 values
        esp_mqtt_client_publish(cli, "d/b", bin, sizeof(bin), 1, 0);
      } else {
        esp_mqtt_client_publish(cli, "dps/" CONFIG_DPS_NODE "/bench", "{\"t\":1,\"v\":[1,2,3,4]}", 0, 1, 0);
      }
      if (xEventGroupWaitBits(s_ev, B_PUB, pdFALSE, pdTRUE, pdMS_TO_TICKS(15000)) & B_PUB)
        t_pub = esp_timer_get_time() - t0;
    }
    esp_mqtt_client_stop(cli);
  }
done:
  esp_wifi_stop();
}

static void sleep_now() {
  rtc_t_sleep = now_rtc_us();
  esp_sleep_enable_timer_wakeup(kSleepUs);
  esp_deep_sleep_start();
}

static void phase2_cycle() {
  int c = rtc_cyc;
  int64_t t_app = esp_timer_get_time();  // time since the 2nd-stage bootloader started the app timer
  rtc_boot[c] = static_cast<int32_t>(now_rtc_us() - rtc_t_sleep - kSleepUs);
  rtc_ip[c] = rtc_conn[c] = rtc_pub[c] = -1;
  rtc_reason[c] = 0;
  int64_t t0 = esp_timer_get_time();
  if (c < kCycSilent) {
    // silent hour: compare 4 (replayed) measurements with the stored plan, append to the history
    volatile int send = 0;
    for (int j = 0; j < 4; j++) {
      const dps_var_t *d = &dps_vars[kNode4[j]];
      int k = DPS_L + c;
      send += fabs(static_cast<double>(d->y[k]) - d->val[rtc_plan[j][c % DPS_NOUT] + 128]) > 0.1 * d->scale;
      memmove(rtc_hist[j], rtc_hist[j] + 1, DPS_L - 1);
      rtc_hist[j][DPS_L - 1] = d->out2in[rtc_plan[j][c % DPS_NOUT] + 128];
    }
  } else if (c < kCycSilent + kCycReplan) {
    // re-plan hour: TFLM init (interpreter + AllocateTensors) and one 24 h inference per variable
    add_ops();
    auto *arena = static_cast<uint8_t *>(heap_caps_aligned_alloc(16, kArena, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    alignas(tflite::MicroInterpreter) static uint8_t mem[sizeof(tflite::MicroInterpreter)];
    for (int j = 0; j < 4; j++) {
      const bench_model_t *m = nullptr;
      for (int i = 0; i < BN_NMODEL; i++)
        if (bench_models[i].vi == kNode4[j] && !strcmp(bench_models[i].kind, "lstm")) m = &bench_models[i];
      auto *it = new (mem) tflite::MicroInterpreter(tflite::GetModel(m->model), s_res, arena, kArena);
      it->AllocateTensors();
      int8_t q[DPS_L * DPS_NF];
      for (int i = 0; i < DPS_L; i++) {
        int k = DPS_L + c + i;
        q[i * DPS_NF] = rtc_hist[j][i];
        q[i * DPS_NF + 1] = m->qh[2 * dps_hour[k]];
        q[i * DPS_NF + 2] = m->qh[2 * dps_hour[k] + 1];
        q[i * DPS_NF + 3] = m->qd[2 * dps_doy[k]];
        q[i * DPS_NF + 4] = m->qd[2 * dps_doy[k] + 1];
      }
      invoke(it, m, q, rtc_plan[j], nullptr);
      it->~MicroInterpreter();
    }
    heap_caps_free(arena);
  } else {
    int w = c - kCycSilent - kCycReplan;  // index of the Wi-Fi cycle
#if CONFIG_DPS_BENCH_WIFI_FAST
    bool fast = w >= kCycWifi / 2;
#else
    bool fast = false;
#endif
    wifi_message(rtc_ip[c], rtc_conn[c], rtc_pub[c], fast);
    rtc_fast[c] = s_fast;
    rtc_reason[c] = s_reason;
  }
  rtc_work[c] = static_cast<int32_t>(esp_timer_get_time() - t0);
  (void)t_app;
  rtc_cyc++;
  if (rtc_cyc < kCyc) sleep_now();

  vTaskDelay(pdMS_TO_TICKS(3000));  // let USB enumerate before printing
  for (;;) {                        // printed every 5 s until the host has it (USB re-enumeration can drop lines)
    printf("BENCH {\"type\":\"wake\",\"sleep_us\":%d,\"silent\":%d,\"replan\":%d,\"wifi\":%d,\"boot_us\":[", kSleepUs,
           kCycSilent, kCycReplan, kCycWifi);
    for (int i = 0; i < kCyc; i++) printf("%s%ld", i ? "," : "", (long)rtc_boot[i]);
    printf("],\"work_us\":[");
    for (int i = 0; i < kCyc; i++) printf("%s%ld", i ? "," : "", (long)rtc_work[i]);
    printf("],\"wifi_ip_us\":[");
    for (int i = 0; i < kCyc; i++) printf("%s%ld", i ? "," : "", (long)rtc_ip[i]);
    printf("],\"mqtt_conn_us\":[");
    for (int i = 0; i < kCyc; i++) printf("%s%ld", i ? "," : "", (long)rtc_conn[i]);
    printf("],\"mqtt_puback_us\":[");
    for (int i = 0; i < kCyc; i++) printf("%s%ld", i ? "," : "", (long)rtc_pub[i]);
    printf("],\"wifi_fast\":[");
    for (int i = 0; i < kCyc; i++) printf("%s%ld", i ? "," : "", (long)rtc_fast[i]);
    printf("],\"wifi_disconnect_reason\":[");
    for (int i = 0; i < kCyc; i++) printf("%s%ld", i ? "," : "", (long)rtc_reason[i]);
    printf("],\"boot_cfg\":\"%s\"}\nBENCH {\"type\":\"done\"}\n",
#if CONFIG_BOOTLOADER_SKIP_VALIDATE_IN_DEEP_SLEEP
           "skip_validate"
#else
           "default"
#endif
    );
    vTaskDelay(pdMS_TO_TICKS(5000));
  }
}

void dps_bench() {
  if (esp_reset_reason() == ESP_RST_DEEPSLEEP && rtc_cyc >= 0 && rtc_cyc < kCyc) phase2_cycle();
  vTaskDelay(pdMS_TO_TICKS(4000));  // host attaches to USB
#if !CONFIG_DPS_BENCH_SKIP_REPLAY
  phase1();
#endif
  for (int j = 0; j < 4; j++) {     // start state of the cycles: true history, plan = LSTM on it
    memcpy(rtc_hist[j], dps_vars[kNode4[j]].qz, DPS_L);
    memset(rtc_plan[j], 0, DPS_NOUT);
  }
  printf("BENCH {\"type\":\"sleep_cycles_start\",\"cycles\":%d}\n", kCyc);
  fflush(stdout);
  vTaskDelay(pdMS_TO_TICKS(500));
  rtc_cyc = 0;
  sleep_now();
}
#endif  // CONFIG_DPS_BENCH
