"""
cbam.py - CBAM Wrapper for YOLOv8 Model Loading
================================================
Provides a CBAMWrapper that explicitly initializes the CBAM (Convolutional
Block Attention Module) with clear diagnostics, avoiding the opaque
lazy-initialization pattern that was difficult to debug.

The wrapper defers CBAM instantiation until the first forward pass
(because in_channels is only known at that point), but provides
explicit logging at every stage so the loading sequence is transparent.

Reference:
  Woo et al., "CBAM: Convolutional Block Attention Module", ECCV 2018.
"""

import logging
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class CBAMWrapper(nn.Module):
    """
    Explicit CBAM wrapper for Ultralytics YOLOv8 model loading.

    Unlike the previous version that silently imported CBAM inside
    the forward() method, this version:
      - Attempts early import of ultralytics CBAM at module load time
      - Logs whether CBAM was found at module or fallback level
      - Defers actual instantiation to forward() (in_channels unknown
        until first tensor arrives), but with clear log messages
      - Raises informative ImportError if CBAM cannot be loaded

    Args:
        reduction: CBAM channel reduction ratio (default 16).
        use_cbam: If True, initialize CBAM on first forward. If False,
            acts as a pass-through identity (useful for ablation).
    """

    def __init__(self, reduction: int = 16, use_cbam: bool = True):
        super().__init__()
        self.reduction = reduction
        self.use_cbam = use_cbam
        self.cbam = None
        self._initialized = False
        self._device = None

        if use_cbam:
            # Try importing Ultralytics' built-in CBAM at module load time
            self._ultralytics_cbam = self._try_import_cbam()
        else:
            self._ultralytics_cbam = None
            logger.info("[CBAMWrapper] Pass-through mode (use_cbam=False)")

    @staticmethod
    def _try_import_cbam():
        """Attempt to import CBAM from ultralytics. Returns class or None."""
        try:
            from ultralytics.nn.modules.conv import CBAM as UltralyticsCBAM
            logger.info("[CBAMWrapper] Found CBAM in ultralytics.nn.modules.conv")
            return UltralyticsCBAM
        except ImportError:
            logger.warning(
                "[CBAMWrapper] CBAM not found in ultralytics.nn.modules.conv. "
                "This is expected for older ultralytics versions. "
                "CBAMWrapper will remain uninitialized until a compatible "
                "ultralytics version is installed."
            )
            return None

    def _initialize_cbam(self, in_channels: int, device: torch.device):
        """
        Initialize the CBAM module with the given input channels.

        Args:
            in_channels: Number of input channels (from first tensor).
            device: torch.device to place CBAM on.
        """
        if self._initialized:
            return

        if not self.use_cbam:
            logger.debug("[CBAMWrapper] Skip init (use_cbam=False)")
            self._initialized = True
            return

        if self._ultralytics_cbam is None:
            raise ImportError(
                "CBAM not available. Please install a compatible ultralytics "
                "version (>= 8.0.0) that includes nn.modules.conv.CBAM."
            )

        logger.info(
            "[CBAMWrapper] Initializing CBAM: in_channels=%d, reduction=%d, device=%s",
            in_channels, self.reduction, device,
        )

        self.cbam = self._ultralytics_cbam(in_channels, self.reduction)
        self.cbam.to(device)
        self._initialized = True
        self._device = device

        param_count = sum(p.numel() for p in self.cbam.parameters())
        logger.info("[CBAMWrapper] CBAM initialized: %d parameters on %s",
                     param_count, device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass. Initializes CBAM on first call with the input's
        channel count, then runs CBAM attention on subsequent calls.

        Args:
            x: Input tensor of shape [B, C, H, W].

        Returns:
            Tensor with same shape, after CBAM attention.
        """
        if not self._initialized:
            self._initialize_cbam(x.size(1), x.device)

        if self.cbam is None:
            # Pass-through if CBAM unavailable
            return x

        return self.cbam(x)

    def extra_repr(self) -> str:
        return (
            f"reduction={self.reduction}, "
            f"use_cbam={self.use_cbam}, "
            f"initialized={self._initialized}"
        )
