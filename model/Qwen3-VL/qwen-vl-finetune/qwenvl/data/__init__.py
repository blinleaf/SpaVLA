import os as _os
_SPAVLA_DATA_ROOT = _os.environ.get("SPAVLA_DATA_ROOT", "./datasets")
_SPAVLA_OUTPUT_ROOT = _os.environ.get("SPAVLA_OUTPUT_ROOT", "./outputs")
import re
import os

# Dataset roots. Defaults point at the configured dataset directory; override with env vars
# if you move the data. (SENSENOVA_SI_800K_ROOT / SPAR_7M_RGBD_ROOT below follow the
# same pattern.)
CLUSTER_PRETRAIN = os.environ.get(
    "CLUSTER_PRETRAIN",
    f"{_SPAVLA_DATA_ROOT}/ref_spatial_qwen3vl_connector",
)

# Define placeholders for dataset paths
CAMBRIAN_737K = {
    "annotation_path": "PATH_TO_CAMBRIAN_737K_ANNOTATION",
    "data_path": "",
}

CAMBRIAN_737K_PACK = {
    "annotation_path": f"PATH_TO_CAMBRIAN_737K_ANNOTATION_PACKED",
    "data_path": f"",
}

MP_DOC = {
    "annotation_path": "PATH_TO_MP_DOC_ANNOTATION",
    "data_path": "PATH_TO_MP_DOC_DATA",
}

CLEVR_MC = {
    "annotation_path": "PATH_TO_CLEVR_MC_ANNOTATION",
    "data_path": "PATH_TO_CLEVR_MC_DATA",
}

VIDEOCHATGPT = {
    "annotation_path": "PATH_TO_VIDEOCHATGPT_ANNOTATION",
    "data_path": "PATH_TO_VIDEOCHATGPT_DATA",
}

# ── RefSpatial 3D pretraining datasets ──────────────────────────────────────
# Images are embedded as absolute paths in the JSONL, data_path is empty.

REFSPATIAL_3D_CHOICE = {
    "annotation_path": f"{CLUSTER_PRETRAIN}/3d_choice_qa.jsonl",
    "data_path": "",
}

REFSPATIAL_3D_VACANT = {
    "annotation_path": f"{CLUSTER_PRETRAIN}/3d_vacant_qa.jsonl",
    "data_path": "",
}

REFSPATIAL_3D_REASONING = {
    "annotation_path": f"{CLUSTER_PRETRAIN}/3d_reasoning_qa.jsonl",
    "data_path": "",
}

REFSPATIAL_SIM_CLEAN = {
    "annotation_path": f"{CLUSTER_PRETRAIN}/sim_subset_clean.jsonl",
    "data_path": "",
}

REFSPATIAL_MULTIVIEW = {
    "annotation_path": f"{CLUSTER_PRETRAIN}/3d_multi_view_qa.jsonl",
    "data_path": "",
}

# ── SenseNova-SI-800K (spatial intelligence) ─────────────────────────────────
SENSENOVA_SI_800K_ROOT = os.environ.get(
    "SENSENOVA_SI_800K_ROOT",
    f"{_SPAVLA_DATA_ROOT}/public/sensenova-si-800k-image-extracted",
)

SENSENOVA_SI_800K = {
    "annotation_path": f"{SENSENOVA_SI_800K_ROOT}/SenseNova-SI-800K-qwen3vl-filtered.jsonl",
    "data_path": SENSENOVA_SI_800K_ROOT,
}

# ── SPAR-7M-RGBD (spatial reasoning, 1-img & 3-img only) ────────────────────
SPAR_7M_RGBD_ROOT = os.environ.get(
    "SPAR_7M_RGBD_ROOT",
    f"{_SPAVLA_DATA_ROOT}/public/spar-7m-extracted",
)

SPAR_7M_RGBD = {
    "annotation_path": f"{SPAR_7M_RGBD_ROOT}/train.jsonl",
    "data_path": SPAR_7M_RGBD_ROOT,
}

SPAR_SINGLE_2M = {
    "annotation_path": f"{SPAR_7M_RGBD_ROOT}/train_single_2m.jsonl",
    "data_path": SPAR_7M_RGBD_ROOT,
}

SPAR_MULTI_2500K = {
    "annotation_path": f"{SPAR_7M_RGBD_ROOT}/train_multi_2.5m.jsonl",
    "data_path": SPAR_7M_RGBD_ROOT,
}

SPAR_3M_BALANCED = {
    "annotation_path": f"{SPAR_7M_RGBD_ROOT}/train_3m_balanced_filtered.jsonl",
    "data_path": SPAR_7M_RGBD_ROOT,
}

SPAR_SUPPLEMENT = {
    "annotation_path": f"{SPAR_7M_RGBD_ROOT}/spar_supplement_1150k.jsonl",
    "data_path": SPAR_7M_RGBD_ROOT,
}

SPAR_7M_RGBD_VAL = {
    "annotation_path": f"{SPAR_7M_RGBD_ROOT}/val.jsonl",
    "data_path": SPAR_7M_RGBD_ROOT,
}

BUNNY_PRETRAIN_LAION_2M = {
    "annotation_path": f"{_SPAVLA_DATA_ROOT}/public/bunny-v1_1-data/pretrain/bunny_pretrain_laion_2m_qwen3vl.jsonl",
    "data_path": f"{_SPAVLA_DATA_ROOT}/public/bunny-v1_1-data/pretrain/images",
}

# ── LLaVA-OneVision Data ──────────────────────────────────────────────────────
LLAVA_OV_ROOT = os.environ.get(
    "LLAVA_OV_ROOT",
    f"{_SPAVLA_DATA_ROOT}/public/LLaVA-OneVision-Data/decoders",
)
LLAVA_OV_VISUAL = f"{LLAVA_OV_ROOT}/visualData"
LLAVA_OV_JSON = f"{LLAVA_OV_ROOT}/llava_format"

LLAVA_OV_SHAREGPT4V_COCO = {
    "annotation_path": f"{LLAVA_OV_JSON}/sharegpt4v_coco_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_SHAREGPT4V_KNOWLEDGE = {
    "annotation_path": f"{LLAVA_OV_JSON}/sharegpt4v_knowledge_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_SHAREGPT4V_LLAVA = {
    "annotation_path": f"{LLAVA_OV_JSON}/sharegpt4v_llava_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_SHAREGPT4V_SAM = {
    "annotation_path": f"{LLAVA_OV_JSON}/sharegpt4v_sam_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_AOKVQA = {
    "annotation_path": f"{LLAVA_OV_JSON}/aokvqa_cauldron_llava_format_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_VISUAL7W = {
    "annotation_path": f"{LLAVA_OV_JSON}/visual7w_cauldron_llava_format_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_VISUALMRC = {
    "annotation_path": f"{LLAVA_OV_JSON}/visualmrc_cauldron_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_VQARAD = {
    "annotation_path": f"{LLAVA_OV_JSON}/vqarad_cauldron_llava_format_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_VSR = {
    "annotation_path": f"{LLAVA_OV_JSON}/vsr_cauldron_llava_format_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_WEBSIGHT = {
    "annotation_path": f"{LLAVA_OV_JSON}/websight_cauldron_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_MAPQA = {
    "annotation_path": f"{LLAVA_OV_JSON}/MapQA_MathV360K_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_VISUALWEBINSTRUCT = {
    "annotation_path": f"{LLAVA_OV_JSON}/VisualWebInstruct_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_MAGPIE_MT = {
    "annotation_path": f"{LLAVA_OV_JSON}/magpie_pro_l3_80b_mt_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_MAGPIE_ST = {
    "annotation_path": f"{LLAVA_OV_JSON}/magpie_pro_l3_80b_st_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_MAGPIE_MT_HALF = {
    "annotation_path": f"{LLAVA_OV_JSON}/magpie_pro_l3_80b_mt_half_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_MAGPIE_ST_HALF = {
    "annotation_path": f"{LLAVA_OV_JSON}/magpie_pro_l3_80b_st_half_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_VISION_FLAN = {
    "annotation_path": f"{LLAVA_OV_JSON}/vision_flan_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_TALLYQA = {
    "annotation_path": f"{LLAVA_OV_JSON}/tallyqa_cauldron_llava_format_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_IMAGE_TEXTUALIZATION = {
    "annotation_path": f"{LLAVA_OV_JSON}/image_textualization_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_MAVIS_MATH = {
    "annotation_path": f"{LLAVA_OV_JSON}/mavis_math_metagen_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_CLEVR = {
    "annotation_path": f"{LLAVA_OV_JSON}/clevr_cauldron_llava_format_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_GEO170K_QA = {
    "annotation_path": f"{LLAVA_OV_JSON}/geo170k_qa_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_GEO170K_ALIGN = {
    "annotation_path": f"{LLAVA_OV_JSON}/geo170k_align_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_SUPER_CLEVR = {
    "annotation_path": f"{LLAVA_OV_JSON}/super_clevr_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_ALLAVA_LAION4V = {
    "annotation_path": f"{LLAVA_OV_JSON}/allava_instruct_laion4v_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_SCIENCEQA = {
    "annotation_path": f"{LLAVA_OV_JSON}/scienceqa_cauldron_llava_format_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_SCIENCEQA_NONA = {
    "annotation_path": f"{LLAVA_OV_JSON}/scienceqa_nona_context_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_GEOMVERSE = {
    "annotation_path": f"{LLAVA_OV_JSON}/geomverse_cauldron_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_GEOMETRY3K = {
    "annotation_path": f"{LLAVA_OV_JSON}/Geometry3K_MathV360K_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_GEOS = {
    "annotation_path": f"{LLAVA_OV_JSON}/GEOS_MathV360K_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}
LLAVA_OV_GEO3K = {
    "annotation_path": f"{LLAVA_OV_JSON}/geo3k_filtered.json",
    "data_path": LLAVA_OV_VISUAL,
}

# ── MindCube (spatial mental modeling dataset) ───────────────────────────────
MINDCUBE_ROOT = os.environ.get(
    "MINDCUBE_ROOT",
    f"{_SPAVLA_DATA_ROOT}/public/MindCube",
)

MINDCUBE_TRAIN = {
    "annotation_path": f"{MINDCUBE_ROOT}/raw/MindCube_train_conv.jsonl",
    "data_path": MINDCUBE_ROOT,
    "split": "train",
}

MINDCUBE_TEST = {
    "annotation_path": f"{MINDCUBE_ROOT}/raw/MindCube_tinybench.jsonl",
    "data_path": MINDCUBE_ROOT,
    "split": "eval_only",
}

MID_TRAINING_ROOT = os.environ.get(
    "MID_TRAINING_ROOT",
    f"{_SPAVLA_DATA_ROOT}/public/mid_training",
)
MID_TRAINING_SENSENOVA_ROOT = os.environ.get(
    "MID_TRAINING_SENSENOVA_ROOT",
    f"{_SPAVLA_DATA_ROOT}/public/sensenova-si-800k-image-extracted",
)
MID_TRAINING_SPAR_ROOT = os.environ.get(
    "MID_TRAINING_SPAR_ROOT",
    f"{_SPAVLA_DATA_ROOT}/public/spar-7m-extracted",
)
MID_TRAINING_LLAVA_ROOT = os.environ.get(
    "MID_TRAINING_LLAVA_ROOT",
    f"{_SPAVLA_DATA_ROOT}/public/LLaVA-OneVision-Data/decoders/visualData",
)
COTRAIN_VQA_SMOKE_ANNOTATION = os.environ.get(
    "COTRAIN_VQA_SMOKE_ANNOTATION",
    f"{_SPAVLA_OUTPUT_ROOT}/spavla/vqa-cotrain-smoke-fixture/fixture.jsonl",
)
COTRAIN_VQA_SMOKE_ROOT = os.environ.get("COTRAIN_VQA_SMOKE_ROOT", "/")
VQA_COTRAIN_20260830_ROOT = os.environ.get(
    "VQA_COTRAIN_20260830_ROOT",
    f"{_SPAVLA_DATA_ROOT}/self/spavla_vqa_cotrain_20260830",
)
VST_PROMPT_CANVAS_INDEX = os.environ.get(
    "VST_PROMPT_CANVAS_INDEX",
    f"{VQA_COTRAIN_20260830_ROOT}/sources/vst/vst_prompt_canvas_by_image.json",
)
VQA_VISUAL_COST_MANIFEST = os.environ.get(
    "VQA_VISUAL_COST_MANIFEST",
    f"{VQA_COTRAIN_20260830_ROOT}/final_vqa/visual_cost_manifest_v2.json",
)
VQA_COTRAIN_20260830_SOURCE_DIRS = {
    # v1 directories remain on disk only as audit evidence; formal/direct
    # readers must use the content-audited strict classifiers.
    "sensenova": "sensenova_strict_v2",
    "spar": "spar_strict_v2",
}

data_dict = {
    "cambrian_737k": CAMBRIAN_737K,
    "cambrian_737k_pack": CAMBRIAN_737K_PACK,
    "mp_doc": MP_DOC,
    "clevr_mc": CLEVR_MC,
    "videochatgpt": VIDEOCHATGPT,
    # RefSpatial 3D pretraining
    "refspatial_3d_choice": REFSPATIAL_3D_CHOICE,
    "refspatial_3d_vacant": REFSPATIAL_3D_VACANT,
    "refspatial_3d_reasoning": REFSPATIAL_3D_REASONING,
    "refspatial_sim_clean": REFSPATIAL_SIM_CLEAN,
    "refspatial_multiview": REFSPATIAL_MULTIVIEW,
    # SenseNova-SI-800K
    "sensenova_si_800k": SENSENOVA_SI_800K,
    # Bunny pretrain LAION-2M
    "bunny_pretrain_laion_2m": BUNNY_PRETRAIN_LAION_2M,
    # SPAR-7M-RGBD
    "spar_7m_rgbd": SPAR_7M_RGBD,
    "spar_7m_rgbd_val": SPAR_7M_RGBD_VAL,
    "spar_3m_balanced": SPAR_3M_BALANCED,
    "spar_supplement": SPAR_SUPPLEMENT,
    "spar_single_2m": SPAR_SINGLE_2M,
    "spar_multi_2500k": SPAR_MULTI_2500K,
    # LLaVA-OneVision
    "llava_ov_sharegpt4v_coco": LLAVA_OV_SHAREGPT4V_COCO,
    "llava_ov_sharegpt4v_knowledge": LLAVA_OV_SHAREGPT4V_KNOWLEDGE,
    "llava_ov_sharegpt4v_llava": LLAVA_OV_SHAREGPT4V_LLAVA,
    "llava_ov_sharegpt4v_sam": LLAVA_OV_SHAREGPT4V_SAM,
    "llava_ov_aokvqa": LLAVA_OV_AOKVQA,
    "llava_ov_visual7w": LLAVA_OV_VISUAL7W,
    "llava_ov_visualmrc": LLAVA_OV_VISUALMRC,
    "llava_ov_vqarad": LLAVA_OV_VQARAD,
    "llava_ov_vsr": LLAVA_OV_VSR,
    "llava_ov_websight": LLAVA_OV_WEBSIGHT,
    "llava_ov_mapqa": LLAVA_OV_MAPQA,
    "llava_ov_visualwebinstruct": LLAVA_OV_VISUALWEBINSTRUCT,
    "llava_ov_magpie_mt": LLAVA_OV_MAGPIE_MT,
    "llava_ov_magpie_st": LLAVA_OV_MAGPIE_ST,
    "llava_ov_magpie_mt_half": LLAVA_OV_MAGPIE_MT_HALF,
    "llava_ov_magpie_st_half": LLAVA_OV_MAGPIE_ST_HALF,
    # LLaVA-OneVision (convert_parquet batch 1-12)
    "llava_ov_vision_flan": LLAVA_OV_VISION_FLAN,
    "llava_ov_tallyqa": LLAVA_OV_TALLYQA,
    "llava_ov_image_textualization": LLAVA_OV_IMAGE_TEXTUALIZATION,
    "llava_ov_mavis_math": LLAVA_OV_MAVIS_MATH,
    "llava_ov_clevr": LLAVA_OV_CLEVR,
    "llava_ov_geo170k_qa": LLAVA_OV_GEO170K_QA,
    "llava_ov_geo170k_align": LLAVA_OV_GEO170K_ALIGN,
    "llava_ov_super_clevr": LLAVA_OV_SUPER_CLEVR,
    "llava_ov_allava_laion4v": LLAVA_OV_ALLAVA_LAION4V,
    "llava_ov_scienceqa": LLAVA_OV_SCIENCEQA,
    "llava_ov_scienceqa_nona": LLAVA_OV_SCIENCEQA_NONA,
    "llava_ov_geomverse": LLAVA_OV_GEOMVERSE,
    "llava_ov_geometry3k": LLAVA_OV_GEOMETRY3K,
    "llava_ov_geos": LLAVA_OV_GEOS,
    "llava_ov_geo3k": LLAVA_OV_GEO3K,
    # MindCube
    "mindcube_train": MINDCUBE_TRAIN,
    "mindcube_test": MINDCUBE_TEST,
    # Mid-training datasets
    "mid_training_sensenova": {
        "annotation_path": f"{MID_TRAINING_ROOT}/sensenova_si_full.jsonl",
        "data_path": MID_TRAINING_SENSENOVA_ROOT,
    },
    "mid_training_spar": {
        "annotation_path": f"{MID_TRAINING_ROOT}/spar_2m.jsonl",
        "data_path": MID_TRAINING_SPAR_ROOT,
    },
    "mid_training_mindcube": {
        "annotation_path": f"{MID_TRAINING_ROOT}/mindcube_300k.jsonl",
        "data_path": MINDCUBE_ROOT,
    },
    "mid_training_embspatial": {
        "annotation_path": f"{_SPAVLA_DATA_ROOT}/mid_training/embspatial_153k.jsonl",
        "data_path": f"{_SPAVLA_DATA_ROOT}/EmbSpatial-Bench",
    },
    "mid_training_llava_ov": {
        "annotation_path": f"{MID_TRAINING_ROOT}/llava_ov_vqa_300k.json",
        "data_path": MID_TRAINING_LLAVA_ROOT,
    },
    "mid_training_llava_ov_extra": {
        "annotation_path": f"{MID_TRAINING_ROOT}/llava_ov_vqa_250k_extra.json",
        "data_path": MID_TRAINING_LLAVA_ROOT,
    },
    # Four-row local validation fixture (1/2/4/8 images). Never used by formal
    # launchers; its path is explicit so a smoke run remains reproducible.
    "cotrain_vqa_smoke": {
        "annotation_path": COTRAIN_VQA_SMOKE_ANNOTATION,
        "data_path": COTRAIN_VQA_SMOKE_ROOT,
    },
    **{
        f"cotrain_20260830_{source_name}": {
            "indexed_manifest": (
                f"{VQA_COTRAIN_20260830_ROOT}/sources/"
                f"{VQA_COTRAIN_20260830_SOURCE_DIRS.get(source_name, source_name)}"
                "/manifest.json"
            ),
            # Source catalogs are intermediate audit/build artifacts.  Only
            # the atomically promoted final_vqa manifest has passed the exact
            # benchmark-content gate and may enter a formal train stream.
            "split": "audit_only",
            **(
                {"vst_bbox_canvas_index": VST_PROMPT_CANVAS_INDEX}
                if source_name == "vst"
                else {}
            ),
        }
        for source_name in (
            "sensenova",
            "spar",
            "vst",
            "sat",
            "mindcube",
            "embspatial",
            "llava",
            "refcoco",
            "refcocog",
        )
    },
    # Optional independent robot-derived VQA source; not added to any existing mix.
    "droid_qa22_vqa_5hz_20260913": {
        "indexed_manifest": os.path.join(os.environ.get("SPAVLA_DROID_QA22_VQA_ROOT",
            f"{_SPAVLA_DATA_ROOT}/self/droid_qa22_vqa_5hz_20260913"), "manifest.json"),
        "visual_cost_manifest": os.path.join(os.environ.get("SPAVLA_DROID_QA22_VQA_ROOT",
            f"{_SPAVLA_DATA_ROOT}/self/droid_qa22_vqa_5hz_20260913"), "visual_costs/manifest.json"),
        "split": "train",
    },
    "fractal_action_decision_vqa_20260913": {
        "indexed_manifest": os.path.join(os.environ.get("SPAVLA_FRACTAL_DECISION_VQA_ROOT",
            f"{_SPAVLA_DATA_ROOT}/self/fractal_action_decision_vqa_20260913"), "manifest.json"),
        "visual_cost_manifest": os.path.join(os.environ.get("SPAVLA_FRACTAL_DECISION_VQA_ROOT",
            f"{_SPAVLA_DATA_ROOT}/self/fractal_action_decision_vqa_20260913"), "visual_costs/manifest.json"),
        "split": "train",
    },
    "bridge_qa22_vqa_20260912": {
        "indexed_manifest": os.path.join(
            os.environ.get("SPAVLA_BRIDGE_QA22_VQA_ROOT", f"{_SPAVLA_DATA_ROOT}/self/bridge_qa22_vqa_20260912"),
            "manifest.json"),
        "visual_cost_manifest": os.path.join(
            os.environ.get("SPAVLA_BRIDGE_QA22_VQA_ROOT", f"{_SPAVLA_DATA_ROOT}/self/bridge_qa22_vqa_20260912"),
            "visual_costs/manifest.json"),
        "split": "train",
    },
    "fractal_qa22_vqa_20260908": {
        "indexed_manifest": os.path.join(
            os.environ.get("SPAVLA_FRACTAL_QA22_VQA_ROOT", f"{_SPAVLA_DATA_ROOT}/self/fractal_qa22_vqa_20260908"),
            "manifest.json"),
        "visual_cost_manifest": os.path.join(
            os.environ.get("SPAVLA_FRACTAL_QA22_VQA_ROOT", f"{_SPAVLA_DATA_ROOT}/self/fractal_qa22_vqa_20260908"),
            "visual_costs/manifest.json"),
        "split": "train",
    },
    "fractal_qa22_vqa_merged_20260908": {
        "indexed_manifest": os.path.join(
            os.environ.get("SPAVLA_FRACTAL_QA22_MERGED_VQA_ROOT", f"{_SPAVLA_DATA_ROOT}/self/fractal_qa22_vqa_merged_20260908"),
            "manifest.json"),
        "visual_cost_manifest": os.path.join(
            os.environ.get("SPAVLA_FRACTAL_QA22_MERGED_VQA_ROOT", f"{_SPAVLA_DATA_ROOT}/self/fractal_qa22_vqa_merged_20260908"),
            "visual_costs/manifest.json"),
        "split": "train",
    },
    "fractal_qa22_vqa_merged_v2_20260908": {
        "indexed_manifest": os.path.join(
            os.environ.get("SPAVLA_FRACTAL_QA22_MERGED_V2_VQA_ROOT", f"{_SPAVLA_DATA_ROOT}/self/fractal_qa22_vqa_merged_v2_20260908"),
            "manifest.json"),
        "visual_cost_manifest": os.path.join(
            os.environ.get("SPAVLA_FRACTAL_QA22_MERGED_V2_VQA_ROOT", f"{_SPAVLA_DATA_ROOT}/self/fractal_qa22_vqa_merged_v2_20260908"),
            "visual_costs/manifest.json"),
        "split": "train",
    },
    # Independent full13k branch: remaining VQA, Bridge-heavy robot sampling.
    "full13k_f41_b408_d31_joint_vqa_20260914": {
        "indexed_manifest": f"{_SPAVLA_DATA_ROOT}/self/spavla_full13k_f41_b408_d31_joint_20260914/vqa/manifest.json",
        "visual_cost_manifest": f"{_SPAVLA_DATA_ROOT}/self/spavla_full13k_f41_b408_d31_joint_20260914/vqa/visual_cost_manifest_v2.json",
        "vst_bbox_canvas_index": VST_PROMPT_CANVAS_INDEX,
        "split": "train",
    },
    "full13k_f41_b254_d31_joint_vqa_20260914": {
        "indexed_manifest": f"{_SPAVLA_DATA_ROOT}/self/spavla_full13k_f41_b254_d31_joint_20260914/vqa/manifest.json",
        "visual_cost_manifest": f"{_SPAVLA_DATA_ROOT}/self/spavla_full13k_f41_b254_d31_joint_20260914/vqa/visual_cost_manifest_v2.json",
        "vst_bbox_canvas_index": VST_PROMPT_CANVAS_INDEX,
        "split": "train",
    },
    # Independent continuation catalog: old 10k VQA suffix + new robot VQA.
    # Existing experiments keep their original entries and schedules.
    "full10k_robot3_f3b5d2_joint_vqa_20260913": {
        "indexed_manifest": f"{_SPAVLA_DATA_ROOT}/self/spavla_full10k_robot3_f3b5d2_joint_20260913/vqa/manifest.json",
        "visual_cost_manifest": f"{_SPAVLA_DATA_ROOT}/self/spavla_full10k_robot3_f3b5d2_joint_20260913/vqa/visual_cost_manifest_v2.json",
        "vst_bbox_canvas_index": VST_PROMPT_CANVAS_INDEX,
        "split": "train",
    },
    "full10k_robot3_all31_joint_vqa_20260913": {
        "indexed_manifest": f"{_SPAVLA_DATA_ROOT}/self/spavla_full10k_robot3_all31_joint_20260913/vqa/manifest.json",
        "visual_cost_manifest": f"{_SPAVLA_DATA_ROOT}/self/spavla_full10k_robot3_all31_joint_20260913/vqa/visual_cost_manifest_v2.json",
        "vst_bbox_canvas_index": VST_PROMPT_CANVAS_INDEX,
        "split": "train",
    },
    "full10k_robot3_joint_vqa_20260913": {
        "indexed_manifest": os.path.join(os.environ.get("SPAVLA_FULL10K_ROBOT3_JOINT_ROOT",
            f"{_SPAVLA_DATA_ROOT}/self/spavla_full10k_robot3_joint_20260913"), "vqa/manifest.json"),
        "visual_cost_manifest": os.path.join(os.environ.get("SPAVLA_FULL10K_ROBOT3_JOINT_ROOT",
            f"{_SPAVLA_DATA_ROOT}/self/spavla_full10k_robot3_joint_20260913"), "vqa/visual_cost_manifest_v2.json"),
        "vst_bbox_canvas_index": VST_PROMPT_CANVAS_INDEX,
        "split": "train",
    },
    "full17m_robot3_f3b5d2_plusqa_vqa_20260916": {
        "indexed_manifest": f"{_SPAVLA_DATA_ROOT}/self/spavla_full17m_robot3_f3b5d2_plusqa_joint_20260916/vqa/manifest.json",
        "visual_cost_manifest": f"{_SPAVLA_DATA_ROOT}/self/spavla_full17m_robot3_f3b5d2_plusqa_joint_20260916/vqa/visual_cost_manifest_v2.json",
        "vst_bbox_canvas_index": VST_PROMPT_CANVAS_INDEX,
        "split": "train",
    },
    "full17m_robot3_f3b5d2_vqa_20260916": {
        "indexed_manifest": f"{_SPAVLA_DATA_ROOT}/self/spavla_full17m_robot3_f3b5d2_joint_20260916/vqa/manifest.json",
        "visual_cost_manifest": f"{_SPAVLA_DATA_ROOT}/self/spavla_full17m_robot3_f3b5d2_joint_20260916/vqa/visual_cost_manifest_v2.json",
        "vst_bbox_canvas_index": VST_PROMPT_CANVAS_INDEX,
        "split": "train",
    },
    "fractal3x_all_joint_vqa_20260908": {
        "indexed_manifest": f"{_SPAVLA_DATA_ROOT}/self/spavla_fractal3x_all_joint_20260908/vqa/manifest.json",
        "visual_cost_manifest": f"{_SPAVLA_DATA_ROOT}/self/spavla_fractal3x_all_joint_20260908/vqa/visual_cost_manifest_v2.json",
        "vst_bbox_canvas_index": VST_PROMPT_CANVAS_INDEX,
        "split": "train",
    },
    "fractal29k_joint_vqa_20260908": {
        "indexed_manifest": f"{_SPAVLA_DATA_ROOT}/self/spavla_fractal29k_joint_20260908/vqa/manifest.json",
        "visual_cost_manifest": f"{_SPAVLA_DATA_ROOT}/self/spavla_fractal29k_joint_20260908/vqa/visual_cost_manifest_v2.json",
        "vst_bbox_canvas_index": VST_PROMPT_CANVAS_INDEX,
        "split": "train",
    },
    "cotrain_stage2_20260830": {
        "indexed_manifest": f"{VQA_COTRAIN_20260830_ROOT}/final_vqa/manifest.json",
        "formal_gate": f"{VQA_COTRAIN_20260830_ROOT}/final_vqa/formal_gate.json",
        "vst_bbox_canvas_index": VST_PROMPT_CANVAS_INDEX,
        # Derived only from image headers and fingerprinted against the formal
        # manifest. Besides exact sampler cost, v2 replaces an entire invalid
        # multi-image exposure with an already promoted same-capability row;
        # it never crops or mutates pixels.
        "visual_cost_manifest": VQA_VISUAL_COST_MANIFEST,
    },
}


def parse_sampling_rate(dataset_name):
    match = re.search(r"%(\d+)$", dataset_name)
    if match:
        return int(match.group(1)) / 100.0
    return 1.0


def data_list(dataset_names, *, purpose="train"):
    config_list = []
    occurrences = {}
    for requested_name in dataset_names:
        sampling_rate = parse_sampling_rate(requested_name)
        dataset_name = re.sub(r"%(\d+)$", "", requested_name)
        if dataset_name in data_dict.keys():
            config = data_dict[dataset_name].copy()
            if purpose == "train" and config.get("split") in {
                "eval_only",
                "audit_only",
            }:
                split_label = str(config["split"]).replace("_", "-")
                raise ValueError(
                    f"dataset {dataset_name!r} is {split_label} and cannot "
                    "be used through --dataset_use for training"
                )
            occurrence = occurrences.get(dataset_name, 0)
            occurrences[dataset_name] = occurrence + 1
            config["name"] = dataset_name
            config["occurrence"] = occurrence
            config["sampling_rate"] = sampling_rate
            config_list.append(config)
        else:
            raise ValueError(f"do not find {dataset_name}")
    return config_list


if __name__ == "__main__":
    dataset_names = ["cambrian_737k"]
    configs = data_list(dataset_names)
    for config in configs:
        print(config)
