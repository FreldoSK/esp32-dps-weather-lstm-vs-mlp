idf_component_register(SRCS "main.cc" "dps_data.cc"
                       INCLUDE_DIRS "."
                       PRIV_REQUIRES esp_wifi esp_netif esp_event esp_timer nvs_flash)
