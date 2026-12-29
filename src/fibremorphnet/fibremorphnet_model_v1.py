"""FibreMorphNet v1 neural architecture and image preprocessing.

The bundled checkpoint supplies all parameters, including the encoder weights.
Checkpoint loading requires exact parameter names and shapes.
"""
from __future__ import annotations
from typing import Optional
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import segmentation_models_pytorch as smp

SCRIPT_VERSION = "FibreMorphNet34_v45"
MODEL_VARIANT = "UNetResNet34_v30_production_four_phase_task_specific_bottleneck_context_DOVCL_5head"
DIAMETER_PRED_MODE = "log"
GRAY_MEAN = 0.5
GRAY_STD = 0.25
SOBEL_STD = 0.5
AMP_HEADS_IN_FP32 = True
EMBED_DIM = 4
LONG_CONTEXT_CHANNELS = 64
LONG_CONTEXT_ASPP_DILATIONS = (1, 3, 6, 12, 18)
LONG_CONTEXT_GLOBAL_POOL = True


def clamp01(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0)

def to_float01(img_u8: np.ndarray) -> np.ndarray:
    if img_u8.dtype == np.uint8:
        return img_u8.astype(np.float32) / 255.0
    img = img_u8.astype(np.float32)
    if img.max() > 1.5:
        img /= 255.0
    return clamp01(img)

def robust_abs_scale(x: np.ndarray, q: float = 99.0, eps: float = 1e-6) -> np.ndarray:
    s = np.percentile(np.abs(x), q)
    s = max(float(s), eps)
    return x / s

def make_input_channels_gray_sobel(img_gray_f01: np.ndarray) -> np.ndarray:
    img = img_gray_f01.astype(np.float32)

    sobel_x = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    sobel_y = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3) / 8.0

    sobel_x = robust_abs_scale(sobel_x, q=99.0)
    sobel_y = robust_abs_scale(sobel_y, q=99.0)

    sobel_x = np.clip(sobel_x, -1.0, 1.0)
    sobel_y = np.clip(sobel_y, -1.0, 1.0)

    ch0 = (img - GRAY_MEAN) / GRAY_STD
    ch1 = sobel_x / SOBEL_STD
    ch2 = sobel_y / SOBEL_STD

    x = np.stack([ch0, ch1, ch2], axis=2).astype(np.float32)
    return x

def preprocess_img_gray_to_tensor(img_gray_f01: np.ndarray) -> torch.Tensor:
    x = make_input_channels_gray_sobel(img_gray_f01)
    return torch.from_numpy(x.transpose(2, 0, 1).astype(np.float32))

def diameter_target_to_px_torch(diameter_target: torch.Tensor) -> torch.Tensor:
    diameter_target = diameter_target.float()
    if DIAMETER_PRED_MODE == "log":
        return torch.expm1(diameter_target.clamp_min(0.0))
    return diameter_target.clamp_min(0.0)

def pred_diameter_raw_to_target(pred_raw: torch.Tensor) -> torch.Tensor:
    pred_raw = pred_raw.float()
    if DIAMETER_PRED_MODE == "log":
        return pred_raw.clamp_min(0.0)
    return F.softplus(pred_raw)

def pred_diameter_raw_to_px(pred_raw: torch.Tensor) -> torch.Tensor:
    pred_t = pred_diameter_raw_to_target(pred_raw)
    return diameter_target_to_px_torch(pred_t)

class ASPP(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dilations=(1, 6, 12, 18)):
        super().__init__()

        branches = []
        for d in dilations:
            if d == 1:
                branches.append(nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                ))
            else:
                branches.append(nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=3,
                              padding=d, dilation=d, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                ))

        self.branches = nn.ModuleList(branches)
        self.project = nn.Sequential(
            nn.Conv2d(len(dilations) * out_ch, out_ch,
                      kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        xs = [b(x) for b in self.branches]
        x = torch.cat(xs, dim=1)
        x = self.project(x)
        return x

class EncoderLongContext(nn.Module):
    """Long-range context computed on the low-resolution encoder bottleneck."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        dilations=(1, 3, 6, 12, 18),
        use_global_pool: bool = True,
    ):
        super().__init__()
        self.use_global_pool = bool(use_global_pool)
        # Reduce the 512-channel ResNet bottleneck before dilated convolutions.
        # This preserves spatial reach while keeping compute and memory modest.
        self.input_reduce = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.aspp = ASPP(out_ch, out_ch, dilations=tuple(int(d)
                         for d in dilations))

        if self.use_global_pool:
            # Do not use BatchNorm after 1x1 global pooling; the final batch can
            # contain a single sample.
            self.global_pool = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False),
                nn.ReLU(inplace=True),
            )
            project_in = 2 * out_ch
        else:
            self.global_pool = None
            project_in = out_ch

        self.project = nn.Sequential(
            nn.Conv2d(project_in, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, bottleneck):
        reduced = self.input_reduce(bottleneck)
        local_context = self.aspp(reduced)
        if self.global_pool is None:
            return self.project(local_context)

        global_context = self.global_pool(reduced)
        global_context = F.interpolate(
            global_context,
            size=local_context.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return self.project(torch.cat([local_context, global_context], dim=1))

class ContextFusionHead(nn.Module):
    """Fuse local decoder detail with task-specific low-resolution context."""

    def __init__(
        self,
        decoder_ch: int,
        context_ch: int,
        hidden_ch: int,
        out_ch: int,
        use_aspp: bool = False,
    ):
        super().__init__()
        self.context_adapter = nn.Sequential(
            nn.Conv2d(context_ch, decoder_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(decoder_ch),
            nn.ReLU(inplace=True),
        )
        self.head = ConvHead(
            in_ch=2 * decoder_ch,
            hidden_ch=hidden_ch,
            out_ch=out_ch,
            use_aspp=bool(use_aspp),
        )

    def forward(self, decoder_features, lowres_context):
        context = self.context_adapter(lowres_context)
        context = F.interpolate(
            context,
            size=decoder_features.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        fused = torch.cat([decoder_features, context], dim=1)
        return self.head(fused)

class ConvHead(nn.Module):
    def __init__(self, in_ch: int, hidden_ch: int, out_ch: int, use_aspp: bool = False):
        super().__init__()
        self.use_aspp = use_aspp

        if use_aspp:
            self.context = ASPP(in_ch, hidden_ch)
            first_in = hidden_ch
        else:
            self.context = nn.Identity()
            first_in = in_ch

        self.block = nn.Sequential(
            nn.Conv2d(first_in, hidden_ch, kernel_size=3,
                      padding=1, bias=False),
            nn.BatchNorm2d(hidden_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3,
                      padding=1, bias=False),
            nn.BatchNorm2d(hidden_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_ch, out_ch, kernel_size=1, bias=True),
        )

    def forward(self, x):
        x = self.context(x)
        x = self.block(x)
        return x

def _validate_long_context_config():
    if int(LONG_CONTEXT_CHANNELS) < 1:
        raise ValueError("LONG_CONTEXT_CHANNELS must be positive")
    dilations = tuple(int(d) for d in LONG_CONTEXT_ASPP_DILATIONS)
    if not dilations or any(d < 1 for d in dilations):
        raise ValueError(
            "LONG_CONTEXT_ASPP_DILATIONS must contain positive integers")
    if tuple(sorted(set(dilations))) != dilations:
        raise ValueError(
            "LONG_CONTEXT_ASPP_DILATIONS must be unique and increasing")

class UNetDiameterOrientationValidity(nn.Module):
    def __init__(self):
        super().__init__()
        _validate_long_context_config()
        self.backbone = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=3,
            classes=1,
            activation=None,
        )
        self._make_encoder_stem_fine()

        feat_ch = None
        bottleneck_ch = None
        sh = self.backbone.segmentation_head
        if feat_ch is None and isinstance(sh, nn.Sequential) and len(sh) > 0 and hasattr(sh[0], "in_channels"):
            feat_ch = sh[0].in_channels
        if feat_ch is None and hasattr(sh, "conv2d") and hasattr(sh.conv2d, "in_channels"):
            feat_ch = sh.conv2d.in_channels
        encoder_out_channels = getattr(
            self.backbone.encoder, "out_channels", None)
        if encoder_out_channels:
            bottleneck_ch = int(encoder_out_channels[-1])

        if feat_ch is None or bottleneck_ch is None:
            with torch.no_grad():
                dummy = torch.zeros(1, 3, 64, 64)
                feats = self.backbone.encoder(dummy)
                if bottleneck_ch is None:
                    bottleneck_ch = int(feats[-1].shape[1])
                try:
                    dec = self.backbone.decoder(feats)
                except TypeError:
                    dec = self.backbone.decoder(*feats)
                if feat_ch is None:
                    feat_ch = int(dec.shape[1])

        # Diameter, validity, and centerline use independent long-context
        # branches. Their parameters are intentionally not shared because the
        # three targets require different interpretations of the same bottleneck.
        self.diameter_context = EncoderLongContext(
            bottleneck_ch,
            int(LONG_CONTEXT_CHANNELS),
            dilations=LONG_CONTEXT_ASPP_DILATIONS,
            use_global_pool=LONG_CONTEXT_GLOBAL_POOL,
        )
        self.validity_context = EncoderLongContext(
            bottleneck_ch,
            int(LONG_CONTEXT_CHANNELS),
            dilations=LONG_CONTEXT_ASPP_DILATIONS,
            use_global_pool=LONG_CONTEXT_GLOBAL_POOL,
        )
        self.centerline_context = EncoderLongContext(
            bottleneck_ch,
            int(LONG_CONTEXT_CHANNELS),
            dilations=LONG_CONTEXT_ASPP_DILATIONS,
            use_global_pool=LONG_CONTEXT_GLOBAL_POOL,
        )
        self.diameter_head = ContextFusionHead(
            decoder_ch=feat_ch,
            context_ch=int(LONG_CONTEXT_CHANNELS),
            hidden_ch=feat_ch,
            out_ch=1,
            use_aspp=True,
        )
        self.orientation_head = ConvHead(
            feat_ch, hidden_ch=feat_ch, out_ch=2, use_aspp=False)
        self.validity_head = ContextFusionHead(
            decoder_ch=feat_ch,
            context_ch=int(LONG_CONTEXT_CHANNELS),
            hidden_ch=feat_ch,
            out_ch=1,
        )
        self.centerline_head = ContextFusionHead(
            decoder_ch=feat_ch,
            context_ch=int(LONG_CONTEXT_CHANNELS),
            hidden_ch=feat_ch,
            out_ch=1,
            use_aspp=False,
        )
        self.embedding_head = ConvHead(
            feat_ch, hidden_ch=feat_ch, out_ch=int(EMBED_DIM), use_aspp=True)

    def _make_encoder_stem_fine(self):
        enc = self.backbone.encoder
        if hasattr(enc, "conv1"):
            enc.conv1.stride = (1, 1)
        if hasattr(enc, "maxpool"):
            enc.maxpool = nn.Identity()

    def forward_shared(self, x):
        """Run the shared encoder/decoder once and expose reusable features."""
        feats = self.backbone.encoder(x)
        try:
            dec = self.backbone.decoder(feats)
        except TypeError:
            dec = self.backbone.decoder(*feats)
        return dec, feats[-1]

    def prepare_head_features(self, dec, bottleneck, heads_fp32: Optional[bool] = None):
        """Prepare one shared decoder/bottleneck representation for all heads.

        When AMP_HEADS_IN_FP32 is enabled, the full-resolution decoder cast is
        created only once and then reused by the sequential task heads.
        """
        if heads_fp32 is None:
            heads_fp32 = bool(AMP_HEADS_IN_FP32)
        fp32_active = bool(heads_fp32) and bool(dec.is_cuda)
        if fp32_active:
            return dec.float(), bottleneck.float(), True
        return dec, bottleneck, False

    def forward_diameter_from_shared(self, dec_h, bottleneck_h):
        context = self.diameter_context(bottleneck_h)
        return self.diameter_head(dec_h, context)

    def forward_orientation_from_shared(self, dec_h):
        return self.orientation_head(dec_h)

    def forward_validity_from_shared(self, dec_h, bottleneck_h):
        context = self.validity_context(bottleneck_h)
        return self.validity_head(dec_h, context)

    def forward_centerline_from_shared(self, dec_h, bottleneck_h):
        context = self.centerline_context(bottleneck_h)
        return self.centerline_head(dec_h, context)

    def forward_embedding_from_shared(self, dec_h):
        return self.embedding_head(dec_h)

    def forward(self, x, heads_fp32: Optional[bool] = None):
        dec, bottleneck = self.forward_shared(x)
        dec_h, bottleneck_h, fp32_active = self.prepare_head_features(
            dec, bottleneck, heads_fp32=heads_fp32
        )
        if fp32_active:
            with torch.autocast(device_type="cuda", enabled=False):
                diameter = self.forward_diameter_from_shared(dec_h, bottleneck_h)
                orientation = self.forward_orientation_from_shared(dec_h)
                validity = self.forward_validity_from_shared(dec_h, bottleneck_h)
                centerline = self.forward_centerline_from_shared(dec_h, bottleneck_h)
                embedding = self.forward_embedding_from_shared(dec_h)
        else:
            diameter = self.forward_diameter_from_shared(dec_h, bottleneck_h)
            orientation = self.forward_orientation_from_shared(dec_h)
            validity = self.forward_validity_from_shared(dec_h, bottleneck_h)
            centerline = self.forward_centerline_from_shared(dec_h, bottleneck_h)
            embedding = self.forward_embedding_from_shared(dec_h)
        return diameter, orientation, validity, centerline, embedding

def build_model():
    return UNetDiameterOrientationValidity()


def decode_diameter_for_inference(pred_raw):
    """Decode in float32 without an upper cap; filter the analysis domain later."""
    return pred_diameter_raw_to_px(pred_raw)
