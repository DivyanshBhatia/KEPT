"""Unified loader for teacher and distilled-student image-text models.

Two backends:
  * ``open_clip``  — OpenCLIP teachers, MobileCLIP (bundled in open_clip >= 2.26),
                     CLIP-KD / DIME-FM checkpoints saved in open_clip format
                     (pass ``pretrained`` as a local .pt path).
  * ``hf``         — HuggingFace ``transformers`` CLIPModel checkpoints (TinyCLIP).

Every entry returns a ``Encoder`` with ``encode_images(paths)`` and
``encode_texts(strings)`` producing L2-normalised float32 numpy arrays.

Model names / pretrained tags below are the ones published with each paper;
verify against the current open_clip / HF hubs before a full run — tags move.
LAION-400M and DFN checkpoints were trained with QuickGELU: load them with the
"-quickgelu" model names or open_clip warns and the weights run on the wrong activation.
"""
from __future__ import annotations

import dataclasses
import os
from typing import Callable, List, Optional

import numpy as np

try:
    import torch
except ImportError:  # keep import-light for metrics-only use
    torch = None


@dataclasses.dataclass
class ModelSpec:
    name: str                       # short id used in file names
    role: str                       # "teacher" | "student"
    backend: str                    # "open_clip" | "hf" | "timm"
    model_name: str                 # backend-specific architecture id
    pretrained: Optional[str] = None  # open_clip tag or local checkpoint path
    teacher: Optional[str] = None   # name of the teacher this student was distilled from
    notes: str = ""


# ---------------------------------------------------------------------------
# Registry. Teacher ↔ student pairs for the audit.
# ---------------------------------------------------------------------------
REGISTRY: dict[str, ModelSpec] = {
    # --- teachers ---------------------------------------------------------
    "openclip_vitl14_laion400m": ModelSpec(
        name="openclip_vitl14_laion400m", role="teacher", backend="open_clip",
        model_name="ViT-L-14", pretrained="laion400m_e32",   # open_clip>=3 sets QuickGELU from the pretrained cfg
        notes="Teacher used by CLIP-KD (ViT-L/14, LAION-400M).",
    ),
    "openclip_vitb32_laion400m": ModelSpec(
        name="openclip_vitb32_laion400m", role="teacher", backend="open_clip",
        model_name="ViT-B-32-quickgelu", pretrained="laion400m_e32",
        notes="Teacher used by TinyCLIP (OpenCLIP ViT-B/32, LAION-400M).",
    ),
    "openclip_vitl14_datacomp": ModelSpec(
        name="openclip_vitl14_datacomp", role="teacher", backend="open_clip",
        model_name="ViT-L-14", pretrained="datacomp_xl_s13b_b90k",
        notes="One of the DataComp teachers in the MobileCLIP ensemble.",
    ),

    "openclip_vitl14_dfn2b": ModelSpec(
        name="openclip_vitl14_dfn2b", role="teacher", backend="open_clip",
        model_name="ViT-L-14-quickgelu", pretrained="dfn2b",
        notes="DFN-2B ViT-L/14: the teacher family MobileCLIP2 was distilled from (ensemble of DFN models).",
    ),
    # second DFN teacher used in the MobileCLIP2 ensemble (39B samples seen); verify the tag with open_clip.list_pretrained()
    "openclip_vitl14_dfn2b_s39b": ModelSpec(
        name="openclip_vitl14_dfn2b_s39b", role="teacher", backend="open_clip",
        model_name="ViT-L-14", pretrained="dfn2b_s39b",
        notes="DFN-2B ViT-L/14: the teacher family MobileCLIP2 was distilled from (ensemble of DFN models).",
    ),

    # --- students ---------------------------------------------------------
    "tinyclip_vit63m32": ModelSpec(
        name="tinyclip_vit63m32", role="student", backend="hf",
        model_name="wkcn/TinyCLIP-ViT-61M-32-Text-29M-LAION400M",
        teacher="openclip_vitb32_laion400m",
        notes="TinyCLIP (ICCV'23). HF transformers CLIPModel format.",
    ),
    "tinyclip_vit40m32": ModelSpec(
        name="tinyclip_vit40m32", role="student", backend="hf",
        model_name="wkcn/TinyCLIP-ViT-40M-32-Text-19M-LAION400M",
        teacher="openclip_vitb32_laion400m",
        notes="Smaller LAION-400M TinyCLIP; same teacher as the 61M model → a two-rung ladder.",
    ),
    "tinyclip_vit39m16": ModelSpec(
        name="tinyclip_vit39m16", role="student", backend="hf",
        model_name="wkcn/TinyCLIP-ViT-39M-16-Text-19M-YFCC15M",
        teacher="openclip_vitb32_laion400m",
        notes="Smaller TinyCLIP; trained on YFCC-15M.",
    ),
    "mobileclip_s1": ModelSpec(
        name="mobileclip_s1", role="student", backend="open_clip",
        model_name="MobileCLIP-S1", pretrained="datacompdr",
        teacher="openclip_vitl14_datacomp",
        notes="MobileCLIP (CVPR'24). open_clip ships S1/S2/B configs (S0 is only in Apple's package).",
    ),
    "mobileclip_s2": ModelSpec(
        name="mobileclip_s2", role="student", backend="open_clip",
        model_name="MobileCLIP-S2", pretrained="datacompdr",
        teacher="openclip_vitl14_datacomp",
    ),
    "mobileclip_b": ModelSpec(
        name="mobileclip_b", role="student", backend="open_clip",
        model_name="MobileCLIP-B", pretrained="datacompdr",
        teacher="openclip_vitl14_datacomp",
    ),
    # --- capacity controls: student-sized models trained FROM SCRATCH on the teacher's data.
    # Not distilled. Scored exactly like students (teacher-relative kept) to separate
    # "distillation loses structure" from "a model this small cannot hold it".
    "scratch_vitb32_datacomp": ModelSpec(
        name="scratch_vitb32_datacomp", role="student", backend="open_clip",
        model_name="ViT-B-32", pretrained="datacomp_xl_s13b_b90k",
        teacher="openclip_vitl14_datacomp",
        notes="ViT-B/32 trained on the same DataComp-XL 13B-sample run as the ViT-L/14 teacher; no distillation.",
    ),
    "scratch_vitb16_datacomp": ModelSpec(
        name="scratch_vitb16_datacomp", role="student", backend="open_clip",
        model_name="ViT-B-16", pretrained="datacomp_xl_s13b_b90k",
        teacher="openclip_vitl14_datacomp",
        notes="ViT-B/16 from the same DataComp-XL run as the ViT-L/14 teacher; architecture-matched control for MobileCLIP-B.",
    ),
    "scratch_vitb16_dfn2b": ModelSpec(
        name="scratch_vitb16_dfn2b", role="student", backend="open_clip",
        model_name="ViT-B-16-quickgelu", pretrained="dfn2b",
        teacher="openclip_vitl14_dfn2b",
        notes="DFN-2B ViT-B/16 trained from scratch on the same data as the DFN ViT-L/14 teacher; no distillation.",
    ),
    # MobileCLIP2 (TMLR'25): same recipe, DFN-2B teachers; a second size sweep
    "mobileclip2_s0": ModelSpec(
        name="mobileclip2_s0", role="student", backend="open_clip",
        model_name="MobileCLIP2-S0", pretrained="dfndr2b",
        teacher="openclip_vitl14_dfn2b",
        notes="MobileCLIP2 (TMLR'25); distilled from an ensemble of DFN ViT-L/14 teachers — dfn2b is one of them.",
    ),
    "mobileclip2_s2": ModelSpec(
        name="mobileclip2_s2", role="student", backend="open_clip",
        model_name="MobileCLIP2-S2", pretrained="dfndr2b", teacher="openclip_vitl14_dfn2b",
    ),
    "mobileclip2_b": ModelSpec(
        name="mobileclip2_b", role="student", backend="open_clip",
        model_name="MobileCLIP2-B", pretrained="dfndr2b", teacher="openclip_vitl14_dfn2b",
    ),
    # --- MobileCLIP2 upper ladder, incl. the teacher's own architecture (ViT-L/14) trained with the recipe
    "mobileclip2_s3": ModelSpec(
        name="mobileclip2_s3", role="student", backend="open_clip",
        model_name="MobileCLIP2-S3", pretrained="dfndr2b", teacher="openclip_vitl14_dfn2b",
        notes="125M image params; needs open_clip >= 3.2",
    ),
    "mobileclip2_s4": ModelSpec(
        name="mobileclip2_s4", role="student", backend="open_clip",
        model_name="MobileCLIP2-S4", pretrained="dfndr2b", teacher="openclip_vitl14_dfn2b",
        notes="322M image params; needs open_clip >= 3.2",
    ),
    "mobileclip2_l14": ModelSpec(
        name="mobileclip2_l14", role="student", backend="open_clip",
        model_name="MobileCLIP2-L-14", pretrained="dfndr2b", teacher="openclip_vitl14_dfn2b",
        notes="ViT-L/14 = the teacher's architecture, trained with the MobileCLIP2 recipe on DFNDR-2B: "
              "zero capacity gap, so any loss vs the DFN ViT-L/14 teacher is the recipe's.",
    ),
    "mobileclip_b_lt": ModelSpec(
        name="mobileclip_b_lt", role="student", backend="open_clip",
        model_name="MobileCLIP-B", pretrained="datacompdr_lt", teacher="openclip_vitl14_datacomp",
        notes="MobileCLIP-B long-trained (36B seen samples vs 13B): does more training close the v1 recipe's gap?",
    ),
    # --- CLIP-KD (CVPR'24): feature + interactive-contrastive distillation on CC3M+12M from the LAION-400M ViT-L/14.
    # Students AND their no-KD baselines are released, trained on the same data with the same architecture:
    # the tightest capacity control available.  bash scripts/get_datasets.sh clipkd  downloads the four files.
    "clipkd_vitb16": ModelSpec(
        name="clipkd_vitb16", role="student", backend="open_clip",
        model_name="ViT-B-16",
        pretrained="checkpoints/clipkd/ViT-L-14_laion400m_kd_ViT-B-16_cc3m_12m_ep32.pt",
        teacher="openclip_vitl14_laion400m",
        notes="CLIP-KD ViT-B/16 student (57.5% IN zero-shot).",
    ),
    "clipkd_vitt16": ModelSpec(
        name="clipkd_vitt16", role="student", backend="open_clip",
        model_name="ViT-T-16",        # custom config shipped in configs/openclip/ViT-T-16.json
        pretrained="checkpoints/clipkd/ViT-L-14_laion400m_kd_ViT-T-16_cc3m_12m_ep32.pt",
        teacher="openclip_vitl14_laion400m",
        notes="CLIP-KD ViT-T/16 student (40.9% IN zero-shot).",
    ),
    "scratch_vitb16_cc12m": ModelSpec(
        name="scratch_vitb16_cc12m", role="student", backend="open_clip",
        model_name="ViT-B-16", pretrained="checkpoints/clipkd/ViT_B_16_cc3m_12m_ep32.pt",
        teacher="openclip_vitl14_laion400m",
        notes="CLIP-KD's no-KD baseline: same architecture, same CC3M+12M data, no teacher (37.0% IN).",
    ),
    "scratch_vitt16_cc12m": ModelSpec(
        name="scratch_vitt16_cc12m", role="student", backend="open_clip",
        model_name="ViT-T-16", pretrained="checkpoints/clipkd/ViT_T_16_cc3m_12m_ep32.pt",
        teacher="openclip_vitl14_laion400m",
        notes="CLIP-KD's no-KD ViT-T/16 baseline (30.6% IN).",
    ),
    # DIME-FM (ICCV'23) has no public checkpoint as of Dec 2026; not registered.
}


# ---------------------------------------------------------------------------
# DINOv2 (self-supervised; the released S/B/L are distilled from the ViT-g/14 teacher).  Image-only: no text
# encoder, so text-to-image / zero-shot steps are skipped for these models.  Backend "timm": CLS-token features
# at 224 px (pos-embed resampled from 518).  Verify names with timm.list_models('*dinov2*') before a full run.
# ---------------------------------------------------------------------------
REGISTRY.update({
    "dinov2_vitg14": ModelSpec(
        name="dinov2_vitg14", role="teacher", backend="timm",
        model_name="vit_giant_patch14_dinov2.lvd142m",
        notes="DINOv2 ViT-g/14 teacher (1.1B params): the model the released S/B/L were distilled from.",
    ),
    "dinov2_vitl14": ModelSpec(
        name="dinov2_vitl14", role="student", backend="timm",
        model_name="vit_large_patch14_dinov2.lvd142m", teacher="dinov2_vitg14",
        notes="DINOv2 ViT-L/14, distilled from ViT-g/14.",
    ),
    "dinov2_vitb14": ModelSpec(
        name="dinov2_vitb14", role="student", backend="timm",
        model_name="vit_base_patch14_dinov2.lvd142m", teacher="dinov2_vitg14",
        notes="DINOv2 ViT-B/14, distilled from ViT-g/14.",
    ),
    "dinov2_vits14": ModelSpec(
        name="dinov2_vits14", role="student", backend="timm",
        model_name="vit_small_patch14_dinov2.lvd142m", teacher="dinov2_vitg14",
        notes="DINOv2 ViT-S/14, distilled from ViT-g/14.",
    ),
})


# ---------------------------------------------------------------------------
# DeiT (supervised ImageNet-1k distillation with a CONVOLUTIONAL teacher): the released DeiT-Ti/S/B "distilled"
# checkpoints were trained with hard-label distillation from RegNetY-16GF (Touvron et al., ICML 2021); the
# non-distilled DeiT-Ti/S/B are the same architectures trained without a teacher (scratch comparisons).
# Features: teacher = global-pooled RegNet features (3024-d); students = (CLS + distillation token)/2 pre-logits,
# which is what timm returns at inference with num_classes=0.  Image-only.  Verify names with
# timm.list_models('regnety_160*') and timm.list_models('deit_*distilled*') before a full run.
# ---------------------------------------------------------------------------
REGISTRY.update({
    "regnety160_deit": ModelSpec(
        name="regnety160_deit", role="teacher", backend="timm",
        model_name="regnety_160.deit_in1k",
        notes="RegNetY-16GF, the DeiT distillation teacher (timm weights from the DeiT release).",
    ),
    "deit_tiny_dist": ModelSpec(name="deit_tiny_dist", role="student", backend="timm",
        model_name="deit_tiny_distilled_patch16_224.fb_in1k", teacher="regnety160_deit", notes="DeiT-Ti distilled."),
    "deit_small_dist": ModelSpec(name="deit_small_dist", role="student", backend="timm",
        model_name="deit_small_distilled_patch16_224.fb_in1k", teacher="regnety160_deit", notes="DeiT-S distilled."),
    "deit_base_dist": ModelSpec(name="deit_base_dist", role="student", backend="timm",
        model_name="deit_base_distilled_patch16_224.fb_in1k", teacher="regnety160_deit", notes="DeiT-B distilled."),
    # class-token-only readouts of the distilled checkpoints (sensitivity check for the token-mean readout above)
    "deit_tiny_dist_cls": ModelSpec(name="deit_tiny_dist_cls", role="student", backend="timm",
        model_name="deit_tiny_distilled_patch16_224.fb_in1k#cls", teacher="regnety160_deit", notes="DeiT-Ti distilled, class token only."),
    "deit_small_dist_cls": ModelSpec(name="deit_small_dist_cls", role="student", backend="timm",
        model_name="deit_small_distilled_patch16_224.fb_in1k#cls", teacher="regnety160_deit", notes="DeiT-S distilled, class token only."),
    "deit_base_dist_cls": ModelSpec(name="deit_base_dist_cls", role="student", backend="timm",
        model_name="deit_base_distilled_patch16_224.fb_in1k#cls", teacher="regnety160_deit", notes="DeiT-B distilled, class token only."),
    "deit_tiny": ModelSpec(name="deit_tiny", role="student", backend="timm",
        model_name="deit_tiny_patch16_224.fb_in1k", teacher="regnety160_deit", notes="DeiT-Ti, no distillation (scratch comparison)."),
    "deit_small": ModelSpec(name="deit_small", role="student", backend="timm",
        model_name="deit_small_patch16_224.fb_in1k", teacher="regnety160_deit", notes="DeiT-S, no distillation (scratch comparison)."),
    "deit_base": ModelSpec(name="deit_base", role="student", backend="timm",
        model_name="deit_base_patch16_224.fb_in1k", teacher="regnety160_deit", notes="DeiT-B, no distillation (scratch comparison)."),
})


# ---------------------------------------------------------------------------
# Encoder wrapper
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class Encoder:
    spec: ModelSpec
    encode_images: Callable[[List[str]], np.ndarray]
    encode_texts: Callable[[List[str]], np.ndarray]


def _l2n(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def _batched(fn, items, batch_size):
    out = []
    for i in range(0, len(items), batch_size):
        out.append(fn(items[i:i + batch_size]))
    return np.concatenate(out, axis=0) if out else np.zeros((0, 0), np.float32)


def load_encoder(spec: ModelSpec, device: Optional[str] = None, batch_size: int = 128) -> Encoder:
    if torch is None:
        raise RuntimeError("torch is required to load models")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    if spec.backend == "open_clip":
        import open_clip
        from PIL import Image

        cfg_dir = os.path.join(os.path.dirname(__file__), "..", "configs", "openclip")
        if os.path.isdir(cfg_dir):
            try:
                open_clip.add_model_config(cfg_dir)      # e.g. ViT-T-16 (CLIP-KD)
            except Exception:
                pass
        if spec.pretrained and os.path.exists(spec.pretrained):
            model, _, preprocess = open_clip.create_model_and_transforms(spec.model_name, pretrained=None)
            try:
                sd = torch.load(spec.pretrained, map_location="cpu")
            except Exception:   # full training checkpoints (CLIP-KD) carry numpy scalars; torch>=2.6 refuses them in safe mode
                sd = torch.load(spec.pretrained, map_location="cpu", weights_only=False)
            sd = sd.get("state_dict", sd)
            sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
            missing, unexpected = model.load_state_dict(sd, strict=False)
            missing = [k for k in missing if not k.startswith("logit_scale")]
            if unexpected or missing:
                print(f"  [{spec.name}] loaded {spec.pretrained}: {len(unexpected)} unexpected, {len(missing)} missing keys"
                      + (f" (missing: {missing[:5]}...)" if missing else ""))
            if missing:
                raise RuntimeError(f"{spec.name}: checkpoint does not match architecture {spec.model_name}")
        else:
            if spec.pretrained and spec.pretrained.endswith(".pt"):
                raise FileNotFoundError(f"{spec.name}: checkpoint {spec.pretrained} not found; see scripts/get_datasets.sh")
            model, _, preprocess = open_clip.create_model_and_transforms(
                spec.model_name, pretrained=spec.pretrained)
        tokenizer = open_clip.get_tokenizer(spec.model_name)
        model = model.to(device).eval()

        @torch.no_grad()
        def _img(paths):
            ims = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in paths]).to(device)
            return model.encode_image(ims).float().cpu().numpy()

        @torch.no_grad()
        def _txt(texts):
            toks = tokenizer(texts).to(device)
            return model.encode_text(toks).float().cpu().numpy()

    elif spec.backend == "hf":
        from PIL import Image
        from transformers import CLIPModel, CLIPProcessor

        model = CLIPModel.from_pretrained(spec.model_name).to(device).eval()
        proc = CLIPProcessor.from_pretrained(spec.model_name)

        def _as_tensor(x):
            # transformers >= 4.5x returns output objects from get_*_features; older returns tensors
            if torch.is_tensor(x):
                return x
            for attr in ("image_embeds", "text_embeds", "pooler_output"):
                if getattr(x, attr, None) is not None:
                    return getattr(x, attr)
            return x[0]

        @torch.no_grad()
        def _img(paths):
            ims = [Image.open(p).convert("RGB") for p in paths]
            inp = proc(images=ims, return_tensors="pt").to(device)
            # version-independent path: vision tower → pooled → visual_projection
            vo = model.vision_model(pixel_values=inp["pixel_values"])
            feats = model.visual_projection(_as_tensor(vo))
            return feats.float().cpu().numpy()

        @torch.no_grad()
        def _txt(texts):
            inp = proc(text=texts, return_tensors="pt", padding=True, truncation=True).to(device)
            to = model.text_model(input_ids=inp["input_ids"], attention_mask=inp.get("attention_mask"))
            feats = model.text_projection(_as_tensor(to))
            return feats.float().cpu().numpy()
    elif spec.backend == "timm":
        import timm
        from PIL import Image
        tname, _, readout = spec.model_name.partition("#")   # "<timm name>#cls" = class token only (DeiT sensitivity check)
        try:   # ViTs accept img_size (DINOv2 pos-embed resampled from 518); CNN teachers such as RegNetY do not
            model = timm.create_model(tname, pretrained=True, num_classes=0, img_size=224).to(device).eval()
        except TypeError:
            model = timm.create_model(tname, pretrained=True, num_classes=0).to(device).eval()
        cfg = timm.data.resolve_data_config({}, model=model)
        cfg["input_size"] = (3, 224, 224)              # every timm model here is run at 224 px
        preprocess = timm.data.create_transform(**cfg, is_training=False)

        @torch.no_grad()
        def _img(paths):
            ims = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in paths]).to(device)
            if readout == "cls":                            # final class token alone, bypassing timm's (cls+dist)/2 pre-logits
                return model.forward_features(ims)[:, 0].float().cpu().numpy()
            return model(ims).float().cpu().numpy()        # pooled (CLS) features, pre-normalisation

        _txt = None
    else:
        raise ValueError(f"unknown backend {spec.backend}")

    return Encoder(
        spec=spec,
        encode_images=lambda paths: _l2n(_batched(_img, list(paths), batch_size)),
        encode_texts=(lambda texts: _l2n(_batched(_txt, list(texts), batch_size))) if _txt is not None else None,
    )


def pairs(student_names: List[str]) -> List[tuple[ModelSpec, ModelSpec]]:
    """(teacher, student) spec pairs for the requested students."""
    out = []
    for s in student_names:
        st = REGISTRY[s]
        if st.teacher is None:
            raise ValueError(f"{s} has no teacher recorded")
        out.append((REGISTRY[st.teacher], st))
    return out


def teacher_of(student: str, run_dir: Optional[str] = None) -> str:
    """Teacher name for a student: from the registry, else from runs/<ds>/<student>/meta.json."""
    import os
    if os.environ.get("KEPT_TEACHER"):          # audit against another teacher: KEPT_TEACHER=<name> python scripts/...
        return os.environ["KEPT_TEACHER"]
    if student in REGISTRY and REGISTRY[student].teacher:
        return REGISTRY[student].teacher
    if run_dir:
        import json, os
        meta = os.path.join(run_dir, student, "meta.json")
        if os.path.exists(meta):
            t = json.load(open(meta)).get("model", {}).get("teacher")
            if t:
                return t
    raise KeyError(f"no teacher recorded for {student}")
