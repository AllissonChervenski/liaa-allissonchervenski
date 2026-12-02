#!/usr/bin/env python3
"""Train/export NinaPro DB3 (S11, 12CH, 50 cls) and Khushaba (S1, 2CH, 10 cls) C99 headers + HIL test vectors.

Generates:
  - firmware/esp32s3_wroom/components/semg_core/include/ninapro_db3_weights.h
  - firmware/esp32s3_wroom/components/semg_core/include/khushaba_weights.h
  - reports/dtw_hybrid_benchmark/test_vectors_ninapro_db3.bin
  - reports/dtw_hybrid_benchmark/test_vectors_khushaba.bin
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_khushaba_10_models import (  # noqa: E402
    load_khushaba_subject_split,
    train_khushaba_micro_lda_bundle,
)
from scripts.run_ninapro_db3_10_models import (  # noqa: E402
    load_db3_dataset_split,
    train_db3_micro_lda_bundle,
)
from src.export.export_cnn1d_c_header import format_float_array, format_int_array  # noqa: E402
from src.export.export_dtw_hybrid_c_header import write_dtw_hybrid_test_vectors  # noqa: E402
from src.models.train_cnn1d_quantized import QuantizedCnn1DArtifacts, train_and_quantize_dataset  # noqa: E402
from src.models.train_dtw_and_hybrids import (  # noqa: E402
    DTW_ENV_LEN,
    DTW_SAKOE_W,
    calibrate_hybrid_parameters,
    evaluate_all_10_models_host,
    extract_td_int16_batch,
    fit_dtw_templates_and_envelopes,
    quantize_windows_chunked,
    simulate_c99_cnn1d_backbone_and_logits,
    train_hybrid1_head,
    windows_f32_to_q16,
)

FW_INC_DIR = ROOT / "firmware" / "esp32s3_wroom" / "components" / "semg_core" / "include"
VEC_DIR = ROOT / "reports" / "dtw_hybrid_benchmark"


def _build_full_bundle(
    ds: dict[str, Any],
    lda_bundle: dict[str, Any],
    cnn_art: QuantizedCnn1DArtifacts,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Fit DTW templates, Hybrid-1 head, and calibrate fusion parameters."""
    adc_scale = float(lda_bundle["adc_scale"])
    inv_adc = 1.0 / adc_scale

    tr_win_q16 = windows_f32_to_q16(ds["tr_win"], adc_scale)
    te_win_q16 = windows_f32_to_q16(ds["te_win"], adc_scale)
    tr_lbl = ds["tr_lbl"]
    te_lbl = ds["te_lbl"]
    num_classes = int(ds["num_classes"])

    dtw_b = fit_dtw_templates_and_envelopes(
        tr_win_q16, tr_lbl, inv_adc_scale=inv_adc, num_classes=num_classes, band_w=DTW_SAKOE_W
    )

    tr_td = extract_td_int16_batch(tr_win_q16, lda_bundle["eps_int"], inv_adc)
    tr_fp32 = (tr_win_q16.astype(np.float32) * np.float32(inv_adc)).astype(np.float32)
    x_q_tr, aux_q_tr = quantize_windows_chunked(tr_fp32, tr_td, cnn_art)
    gap_tr, _, _ = simulate_c99_cnn1d_backbone_and_logits(cnn_art, x_q_tr, aux_q_tr)
    hyb1_b = train_hybrid1_head(gap_tr, tr_td, tr_lbl, num_classes=num_classes)

    bundle: dict[str, Any] = {
        "name": ds["name"],
        "num_channels": int(ds["num_channels"]),
        "num_classes": num_classes,
        "lda": lda_bundle,
        "cnn": cnn_art,
        "dtw": dtw_b,
        "hyb1": hyb1_b,
        "fusion": {
            "cascade_tau": 0.99,
            "cascade_use_cnn": 1,
            "gamma_dtw_lda": 1.0,
            "gamma_dtw_cnn": 1.0,
            "tri_tau": 0.99,
            "gamma_tri": 1.0,
        },
    }
    bundle["fusion"] = calibrate_hybrid_parameters(bundle, tr_win_q16, tr_lbl)
    return bundle, te_win_q16, te_lbl


def _render_dataset_header(
    guard: str,
    prefix_macro: str,
    prefix_var: str,
    loader_fn: str,
    bundle: dict[str, Any],
) -> str:
    """Render unified C99 header containing Micro-LDA Q7, CNN-1D INT8, DTW, and Hybrid weights."""
    n_ch = int(bundle["num_channels"])
    n_cls = int(bundle["num_classes"])
    n_td = 5 * n_ch
    n_hyb = 24 + n_td
    lda = bundle["lda"]
    cnn: QuantizedCnn1DArtifacts = bundle["cnn"]
    dtw = bundle["dtw"]
    hyb1 = bundle["hyb1"]
    cal = bundle["fusion"]

    lines: list[str] = [
        f"/* Auto-generated unified C99 weights for {bundle['name']} ({n_ch}CH, {n_cls} classes) */",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "#include <stdint.h>",
        "#include <string.h>",
        '#include "semg_pipeline.h"',
        '#include "cnn1d_inference.h"',
        '#include "dtw_hybrid_engine.h"',
        "",
        f"#define {prefix_macro}_LDA_NUM_CHANNELS  ({n_ch})",
        f"#define {prefix_macro}_LDA_NUM_FEATURES  ({n_td})",
        f"#define {prefix_macro}_LDA_NUM_CLASSES   ({n_cls})",
        f"#define {prefix_macro}_LDA_ADC_SCALE     ({float(lda['adc_scale']):.6f}f)",
        "",
        format_float_array(f"g_{prefix_var}_lda_epsilon", lda["eps_arr"]),
        format_int_array(f"g_{prefix_var}_lda_epsilon_int", "int32_t", lda["eps_int"]),
        format_int_array(f"g_{prefix_var}_lda_classes", "int32_t", lda["classes"]),
        format_float_array(f"g_{prefix_var}_lda_mean", lda["mean"]),
        format_float_array(f"g_{prefix_var}_lda_inv_scale", lda["inv_scale"]),
        format_int_array(f"g_{prefix_var}_lda_zero_var_mask", "uint8_t", lda["zero_mask"]),
        format_int_array(f"g_{prefix_var}_lda_coef_q7", "int8_t", lda["coef_q7"].reshape(-1)),
        format_float_array(f"g_{prefix_var}_lda_weight_scale", lda["weight_scale"]),
        format_float_array(f"g_{prefix_var}_lda_intercept", lda["intercept"]),
        "",
        f"static inline void {loader_fn}(micro_lda_model_t *m, td_feature_extractor_t *td) {{",
        "    memset(m, 0, sizeof(*m));",
        f"    m->num_channels = {prefix_macro}_LDA_NUM_CHANNELS;",
        f"    m->num_features = {prefix_macro}_LDA_NUM_FEATURES;",
        f"    m->num_classes  = {prefix_macro}_LDA_NUM_CLASSES;",
        f"    memcpy(m->classes, g_{prefix_var}_lda_classes, sizeof(g_{prefix_var}_lda_classes));",
        f"    memcpy(m->mean, g_{prefix_var}_lda_mean, sizeof(g_{prefix_var}_lda_mean));",
        f"    memcpy(m->inv_scale, g_{prefix_var}_lda_inv_scale, sizeof(g_{prefix_var}_lda_inv_scale));",
        f"    memcpy(m->zero_var_mask, g_{prefix_var}_lda_zero_var_mask, sizeof(g_{prefix_var}_lda_zero_var_mask));",
        f"    memcpy(m->coef_q7, g_{prefix_var}_lda_coef_q7, sizeof(g_{prefix_var}_lda_coef_q7));",
        f"    memcpy(m->weight_scale, g_{prefix_var}_lda_weight_scale, sizeof(g_{prefix_var}_lda_weight_scale));",
        f"    memcpy(m->intercept, g_{prefix_var}_lda_intercept, sizeof(g_{prefix_var}_lda_intercept));",
        "    if (td != NULL) {",
        "        memset(td, 0, sizeof(*td));",
        f"        td->num_channels = {prefix_macro}_LDA_NUM_CHANNELS;",
        f"        td->inv_scale = 1.0f / {prefix_macro}_LDA_ADC_SCALE;",
        f"        memcpy(td->epsilon, g_{prefix_var}_lda_epsilon, sizeof(g_{prefix_var}_lda_epsilon));",
        f"        memcpy(td->epsilon_int, g_{prefix_var}_lda_epsilon_int, sizeof(g_{prefix_var}_lda_epsilon_int));",
        "    }",
        "}",
        "",
        f"#define {prefix_macro}_IN_QUANT_SCALE    ({float(cnn.in_quant_scale):.9e}f)",
        f"#define {prefix_macro}_CONV1_EFF_SCALE   ({float(cnn.conv1_eff_scale):.9e}f)",
        f"#define {prefix_macro}_CONV2_EFF_SCALE   ({float(cnn.conv2_eff_scale):.9e}f)",
        f"#define {prefix_macro}_FC_EFF_SCALE      ({float(cnn.fc_eff_scale):.9e}f)",
        f"#define {prefix_macro}_AUX_QUANT_SCALE   ({float(cnn.aux_quant_scale):.9e}f)",
        f"#define {prefix_macro}_AUX_EFF_SCALE     ({float(cnn.aux_fc_eff_scale):.9e}f)",
        "",
        format_float_array(f"g_{prefix_var}_in_mean", cnn.in_mean),
        format_float_array(f"g_{prefix_var}_in_inv_std", cnn.in_inv_std),
        format_int_array(f"g_{prefix_var}_conv1_weights", "int8_t", cnn.conv1_weights_q.reshape(-1)),
        format_int_array(f"g_{prefix_var}_conv1_bias", "int32_t", cnn.conv1_bias_q.reshape(-1)),
        format_int_array(f"g_{prefix_var}_conv2_weights", "int8_t", cnn.conv2_weights_q.reshape(-1)),
        format_int_array(f"g_{prefix_var}_conv2_bias", "int32_t", cnn.conv2_bias_q.reshape(-1)),
        format_int_array(f"g_{prefix_var}_fc_weights", "int8_t", cnn.fc_weights_q.reshape(-1)),
        format_int_array(f"g_{prefix_var}_fc_bias", "int32_t", cnn.fc_bias_q.reshape(-1)),
        format_float_array(f"g_{prefix_var}_aux_mean", cnn.aux_mean),
        format_float_array(f"g_{prefix_var}_aux_inv_std", cnn.aux_inv_std),
        format_int_array(f"g_{prefix_var}_aux_fc_weights", "int8_t", cnn.aux_fc_weights_q.reshape(-1)),
        "",
        f"static const cnn1d_model_config_t g_cnn1d_{prefix_var}_config = {{",
        f"    .in_channels      = {n_ch},",
        f"    .num_classes      = {n_cls},",
        f"    .in_mean          = g_{prefix_var}_in_mean,",
        f"    .in_inv_std       = g_{prefix_var}_in_inv_std,",
        f"    .in_quant_scale   = {prefix_macro}_IN_QUANT_SCALE,",
        f"    .conv1_weights    = g_{prefix_var}_conv1_weights,",
        f"    .conv1_bias       = g_{prefix_var}_conv1_bias,",
        f"    .conv1_eff_scale  = {prefix_macro}_CONV1_EFF_SCALE,",
        f"    .conv2_weights    = g_{prefix_var}_conv2_weights,",
        f"    .conv2_bias       = g_{prefix_var}_conv2_bias,",
        f"    .conv2_eff_scale  = {prefix_macro}_CONV2_EFF_SCALE,",
        f"    .fc_weights       = g_{prefix_var}_fc_weights,",
        f"    .fc_bias          = g_{prefix_var}_fc_bias,",
        f"    .fc_eff_scale     = {prefix_macro}_FC_EFF_SCALE,",
        f"    .num_aux_features = {n_td},",
        f"    .aux_mean         = g_{prefix_var}_aux_mean,",
        f"    .aux_inv_std      = g_{prefix_var}_aux_inv_std,",
        f"    .aux_quant_scale  = {prefix_macro}_AUX_QUANT_SCALE,",
        f"    .aux_fc_weights   = g_{prefix_var}_aux_fc_weights,",
        f"    .aux_fc_eff_scale = {prefix_macro}_AUX_EFF_SCALE",
        "};",
        "",
        f"#define {prefix_macro}_DTW_QUANT_SCALE ({float(dtw['env_quant_scale']):.9e}f)",
        "",
        format_float_array(f"g_{prefix_var}_dtw_env_mean", dtw["env_mean"]),
        format_float_array(f"g_{prefix_var}_dtw_env_inv_std", dtw["env_inv_std"]),
        format_int_array(f"g_{prefix_var}_dtw_templates_q", "int8_t", dtw["templates_q"].reshape(-1)),
        format_int_array(f"g_{prefix_var}_dtw_env_upper", "int8_t", dtw["env_upper"].reshape(-1)),
        format_int_array(f"g_{prefix_var}_dtw_env_lower", "int8_t", dtw["env_lower"].reshape(-1)),
        "",
        f"static const dtw_model_config_t g_dtw_{prefix_var}_config = {{",
        f"    .num_channels    = {n_ch},",
        f"    .num_classes     = {n_cls},",
        f"    .env_len         = {DTW_ENV_LEN},",
        f"    .band_w          = {DTW_SAKOE_W},",
        f"    .env_mean        = g_{prefix_var}_dtw_env_mean,",
        f"    .env_inv_std     = g_{prefix_var}_dtw_env_inv_std,",
        f"    .env_quant_scale = {prefix_macro}_DTW_QUANT_SCALE,",
        f"    .templates_q     = g_{prefix_var}_dtw_templates_q,",
        f"    .env_upper       = g_{prefix_var}_dtw_env_upper,",
        f"    .env_lower       = g_{prefix_var}_dtw_env_lower",
        "};",
        "",
        format_int_array(f"g_{prefix_var}_hyb1_classes", "int32_t", hyb1["classes"]),
        format_float_array(f"g_{prefix_var}_hyb1_mean", hyb1["mean"]),
        format_float_array(f"g_{prefix_var}_hyb1_inv_scale", hyb1["inv_scale"]),
        format_int_array(f"g_{prefix_var}_hyb1_zero_mask", "uint8_t", hyb1["zero_mask"]),
        format_int_array(f"g_{prefix_var}_hyb1_coef_q7", "int8_t", hyb1["coef_q7"].reshape(-1)),
        format_float_array(f"g_{prefix_var}_hyb1_w_scale", hyb1["weight_scale"]),
        format_float_array(f"g_{prefix_var}_hyb1_intercept", hyb1["intercept"]),
        "",
        f"static const hybrid_lda_head_t g_hyb1_{prefix_var}_head = {{",
        f"    .num_channels  = {n_ch},",
        f"    .num_features  = {n_hyb},",
        f"    .num_classes   = {n_cls},",
        f"    .classes       = g_{prefix_var}_hyb1_classes,",
        f"    .mean          = g_{prefix_var}_hyb1_mean,",
        f"    .inv_scale     = g_{prefix_var}_hyb1_inv_scale,",
        f"    .zero_var_mask = g_{prefix_var}_hyb1_zero_mask,",
        f"    .coef_q7       = g_{prefix_var}_hyb1_coef_q7,",
        f"    .weight_scale  = g_{prefix_var}_hyb1_w_scale,",
        f"    .intercept     = g_{prefix_var}_hyb1_intercept",
        "};",
        "",
        f"static const hybrid_fusion_config_t g_fusion_{prefix_var}_config = {{",
        f"    .cascade_margin_threshold = {float(cal['cascade_margin_threshold']):.9e}f,",
        f"    .cascade_use_cnn1d_tier2  = {int(cal['cascade_use_cnn1d_tier2'])}U,",
        f"    .gamma_dtw_lda            = {float(cal['gamma_dtw_lda']):.9e}f,",
        f"    .gamma_dtw_cnn            = {float(cal['gamma_dtw_cnn']):.9e}f,",
        f"    .tri_margin_threshold     = {float(cal['tri_margin_threshold']):.9e}f,",
        f"    .gamma_tri_hybrid         = {float(cal['gamma_tri_hybrid']):.9e}f",
        "};",
        "",
        f"#endif /* {guard} */",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export NinaPro DB3 and Khushaba C99 headers + HIL test vectors.")
    parser.add_argument("--db3-subject", default="S11")
    parser.add_argument("--khushaba-subject", default="S1")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--num-vectors", type=int, default=500)
    parser.add_argument("--skip-db3", action="store_true")
    args = parser.parse_args()

    if not args.skip_db3:
        # 1. NinaPro DB3
        print(f"[DB3] Training & exporting {args.db3_subject} (12CH, 50 classes)...")
        db3_ds = load_db3_dataset_split(args.db3_subject, ROOT / "data" / "raw" / "ninapro_db3")
        db3_lda = train_db3_micro_lda_bundle(db3_ds["tr_win"], db3_ds["tr_lbl"], num_classes=db3_ds["num_classes"])
        db3_te_aux = db3_lda["extractor"].extract(db3_ds["te_win"]).astype(np.float32)
        db3_cnn, _, _, _, _ = train_and_quantize_dataset(
            dataset_name="NinaPro_DB3_12CH",
            subject_id=args.db3_subject,
            train_win=db3_ds["tr_win"],
            train_lbl=db3_ds["tr_lbl"],
            test_win=db3_ds["te_win"],
            test_lbl=db3_ds["te_lbl"],
            X_tr_aux=db3_lda["X_tr_aux"],
            X_te_aux=db3_te_aux,
            num_classes=db3_ds["num_classes"],
            epochs=args.epochs,
        )
        db3_bundle, db3_te_q16, db3_te_lbl = _build_full_bundle(db3_ds, db3_lda, db3_cnn)
        _, db3_preds = evaluate_all_10_models_host(db3_bundle, db3_te_q16, db3_te_lbl, include_classic_on2=False)

        db3_hdr = _render_dataset_header(
            guard="NINAPRO_DB3_WEIGHTS_H",
            prefix_macro="DB3",
            prefix_var="db3",
            loader_fn="semg_load_db3_micro_lda",
            bundle=db3_bundle,
        )
        (FW_INC_DIR / "ninapro_db3_weights.h").write_text(db3_hdr, encoding="utf-8")
        write_dtw_hybrid_test_vectors(
            VEC_DIR / "test_vectors_ninapro_db3.bin",
            dataset_code=2,
            bundle=db3_bundle,
            win_q16=db3_te_q16,
            labels=db3_te_lbl,
            preds_mat=db3_preds,
            num_vectors=args.num_vectors,
        )
        print(f"[DB3] Wrote {FW_INC_DIR / 'ninapro_db3_weights.h'} and test_vectors_ninapro_db3.bin")

    # 2. Khushaba
    print(f"[Khushaba] Training & exporting {args.khushaba_subject} (2CH, 10 classes)...")
    kh_raw_dir = ROOT / "data" / "raw" / "khushaba" / "Delsys_2Chans_10Classes_10Subjects_Fingers"
    kh_ds = load_khushaba_subject_split(args.khushaba_subject, kh_raw_dir)
    kh_lda = train_khushaba_micro_lda_bundle(kh_ds["tr_win"], kh_ds["tr_lbl"], num_classes=kh_ds["num_classes"])
    kh_te_aux = kh_lda["extractor"].extract(kh_ds["te_win"]).astype(np.float32)
    kh_cnn, _, _, _, _ = train_and_quantize_dataset(
        dataset_name="Khushaba_2CH",
        subject_id=args.khushaba_subject,
        train_win=kh_ds["tr_win"],
        train_lbl=kh_ds["tr_lbl"],
        test_win=kh_ds["te_win"],
        test_lbl=kh_ds["te_lbl"],
        X_tr_aux=kh_lda["X_tr_aux"],
        X_te_aux=kh_te_aux,
        num_classes=kh_ds["num_classes"],
        epochs=args.epochs,
    )
    kh_bundle, kh_te_q16, kh_te_lbl = _build_full_bundle(kh_ds, kh_lda, kh_cnn)
    _, kh_preds = evaluate_all_10_models_host(kh_bundle, kh_te_q16, kh_te_lbl, include_classic_on2=True)

    kh_hdr = _render_dataset_header(
        guard="KHUSHABA_WEIGHTS_H",
        prefix_macro="KHUSHABA",
        prefix_var="khushaba",
        loader_fn="semg_load_khushaba_micro_lda",
        bundle=kh_bundle,
    )
    (FW_INC_DIR / "khushaba_weights.h").write_text(kh_hdr, encoding="utf-8")
    write_dtw_hybrid_test_vectors(
        VEC_DIR / "test_vectors_khushaba.bin",
        dataset_code=3,
        bundle=kh_bundle,
        win_q16=kh_te_q16,
        labels=kh_te_lbl,
        preds_mat=kh_preds,
        num_vectors=args.num_vectors,
    )
    print(f"[Khushaba] Wrote {FW_INC_DIR / 'khushaba_weights.h'} and test_vectors_khushaba.bin")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
