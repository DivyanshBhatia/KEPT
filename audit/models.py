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
    backend: str                    # "open_clip" | "hf"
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
        model_name="ViT-L-14-quickgelu", pretrained="laion400m_e32",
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
    "clipkd_vitb16": ModelSpec(
        name="clipkd_vitb16", role="student", backend="open_clip",
        model_name="ViT-B-16",
        pretrained="checkpoints/clipkd_vitb16_from_vitl14.pt",   # download from github.com/winycg/CLIP-KD
        teacher="openclip_vitl14_laion400m",
        notes="CLIP-KD (CVPR'24) student; local checkpoint in open_clip format.",
    ),
    "dimefm_vitb32": ModelSpec(
        name="dimefm_vitb32", role="student", backend="open_clip",
        model_name="ViT-B-32",
        pretrained="checkpoints/dimefm_distill_vitb32.pt",      # from cs-people.bu.edu/sunxm/DIME-FM
        teacher="openclip_vitl14_laion400m",
        notes="DIME-FM (ICCV'23) Distill-ViT-B/32. Teacher was CLIP ViT-L/14 (OpenAI).",
    ),
}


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
    else:
        raise ValueError(f"unknown backend {spec.backend}")

    return Encoder(
        spec=spec,
        encode_images=lambda paths: _l2n(_batched(_img, list(paths), batch_size)),
        encode_texts=lambda texts: _l2n(_batched(_txt, list(texts), batch_size)),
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
