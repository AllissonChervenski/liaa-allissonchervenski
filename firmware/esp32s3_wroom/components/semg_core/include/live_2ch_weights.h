/* Auto-generated live 2CH weights (0: Repouso, 1: Fechar, 2: Abrir) + 60/120/180Hz Notch SOS */
#ifndef LIVE_2CH_WEIGHTS_H
#define LIVE_2CH_WEIGHTS_H

#include <stdint.h>
#include <string.h>
#include "semg_pipeline.h"

#define LIVE_2CH_NUM_CHANNELS  (2)
#define LIVE_2CH_NUM_FEATURES  (10)
#define LIVE_2CH_NUM_CLASSES   (3)
#define LIVE_2CH_ADC_SCALE     (1.241212f)
#define LIVE_2CH_NOTCH_SECTIONS (3)

static const float g_live_notch_60hz_sos[3][6] = {
    {9.962442517e-01f, -1.957195997e+00f, 9.962442517e-01f, 1.000000000e+00f, -1.957195997e+00f, 9.924884439e-01f},
    {9.925164580e-01f, -1.845636964e+00f, 9.925164580e-01f, 1.000000000e+00f, -1.845636964e+00f, 9.850329161e-01f},
    {9.888162613e-01f, -1.669770360e+00f, 9.888162613e-01f, 1.000000000e+00f, -1.669770360e+00f, 9.776325226e-01f}
};

static const float g_live_2ch_epsilon[2] = { 3.518923569e+01f, 1.686814499e+01f };
static const int32_t g_live_2ch_epsilon_int[2] = { 44, 21 };
static const int32_t g_live_2ch_classes[3] = { 0, 1, 2 };
static const float g_live_2ch_mean[10] = { 8.379365540e+01f, 6.567499542e+01f, 1.001899948e+02f, 8.404282379e+01f, 1.006355469e+04f, 1.030605273e+04f, 1.839999962e+01f, 2.258192062e+01f, 1.079887009e+01f, 2.495819283e+01f };
static const float g_live_2ch_inv_scale[10] = { 4.453532770e-02f, 1.449764147e-02f, 3.232626989e-02f, 1.087178010e-02f, 2.249702520e-04f, 7.651171472e-05f, 8.189667761e-02f, 4.855722189e-02f, 7.648980618e-02f, 3.499219194e-02f };
static const uint8_t g_live_2ch_zero_var_mask[10] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
static const int8_t g_live_2ch_coef_q7[30] = { 85, -15, -53, -55, -99, 46, -69, -127, 108, 71, -31, 60, -25, 61, 51, -88, 2, 127, -53, -11, -89, -72, 127, -8, 78, 67, 109, 1, -90, -98 };
static const float g_live_2ch_weight_scale[3] = { 6.714390963e-02f, 6.696122885e-02f, 4.119028524e-02f };
static const float g_live_2ch_intercept[3] = { -6.137918472e+00f, -5.559029579e+00f, -1.792743921e+00f };

static inline void semg_load_live_2ch_micro_lda(micro_lda_model_t *m, td_feature_extractor_t *td) {
    memset(m, 0, sizeof(*m));
    m->num_channels = LIVE_2CH_NUM_CHANNELS;
    m->num_features = LIVE_2CH_NUM_FEATURES;
    m->num_classes  = LIVE_2CH_NUM_CLASSES;
    memcpy(m->classes, g_live_2ch_classes, sizeof(g_live_2ch_classes));
    memcpy(m->mean, g_live_2ch_mean, sizeof(g_live_2ch_mean));
    memcpy(m->inv_scale, g_live_2ch_inv_scale, sizeof(g_live_2ch_inv_scale));
    memcpy(m->zero_var_mask, g_live_2ch_zero_var_mask, sizeof(g_live_2ch_zero_var_mask));
    memcpy(m->coef_q7, g_live_2ch_coef_q7, sizeof(g_live_2ch_coef_q7));
    memcpy(m->weight_scale, g_live_2ch_weight_scale, sizeof(g_live_2ch_weight_scale));
    memcpy(m->intercept, g_live_2ch_intercept, sizeof(g_live_2ch_intercept));

    memset(td, 0, sizeof(*td));
    td->num_channels = LIVE_2CH_NUM_CHANNELS;
    memcpy(td->epsilon, g_live_2ch_epsilon, sizeof(g_live_2ch_epsilon));
    memcpy(td->epsilon_int, g_live_2ch_epsilon_int, sizeof(g_live_2ch_epsilon_int));
    td->inv_scale = 1.0f / LIVE_2CH_ADC_SCALE;
}

#endif /* LIVE_2CH_WEIGHTS_H */
