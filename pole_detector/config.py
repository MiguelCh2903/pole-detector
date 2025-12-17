"""Configuration management for pole detector."""

import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    """Model configuration."""
    checkpoint_path: str = "checkpoint_best_total.pth"
    confidence_threshold: float = 0.5
    device: str = "cpu"  # cpu, cuda, mps
    fp16: bool = False  # Half precision for faster inference


@dataclass
class VideoConfig:
    """Video processing configuration."""
    batch_size: int = 1  # Process multiple frames at once
    skip_frames: int = 0  # Skip frames for faster processing (0 = process all)
    resize_width: Optional[int] = None  # Resize width (None = keep original)
    resize_height: Optional[int] = None  # Resize height (None = keep original)
    max_workers: int = 4  # Number of threads for video decoding


@dataclass
class PerformanceConfig:
    """Performance optimization configuration."""
    num_threads: int = 4  # CPU threads for inference
    use_jit: bool = True  # Use TorchScript JIT compilation
    prefetch_frames: int = 5  # Reducido de 10 a 5 para optimizar memoria
    async_decode: bool = True  # Asynchronous video decoding


@dataclass
class OutputConfig:
    """Output configuration."""
    save_video: bool = True
    output_format: str = "mp4"  # mp4, avi
    codec: str = "mp4v"  # mp4v, h264, h265
    draw_boxes: bool = True
    draw_labels: bool = True
    box_thickness: int = 2
    font_scale: float = 0.5


@dataclass
class Config:
    """Main configuration class."""
    model: ModelConfig = field(default_factory=ModelConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    @classmethod
    def from_yaml(cls, path: Path) -> "Config":
        """Load configuration from YAML file."""
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        
        return cls(
            model=ModelConfig(**data.get("model", {})),
            video=VideoConfig(**data.get("video", {})),
            performance=PerformanceConfig(**data.get("performance", {})),
            output=OutputConfig(**data.get("output", {})),
        )
    
    def to_yaml(self, path: Path) -> None:
        """Save configuration to YAML file."""
        data = {
            "model": {
                "checkpoint_path": self.model.checkpoint_path,
                "confidence_threshold": self.model.confidence_threshold,
                "device": self.model.device,
                "fp16": self.model.fp16,
            },
            "video": {
                "batch_size": self.video.batch_size,
                "skip_frames": self.video.skip_frames,
                "resize_width": self.video.resize_width,
                "resize_height": self.video.resize_height,
                "max_workers": self.video.max_workers,
            },
            "performance": {
                "num_threads": self.performance.num_threads,
                "use_jit": self.performance.use_jit,
                "prefetch_frames": self.performance.prefetch_frames,
                "async_decode": self.performance.async_decode,
            },
            "output": {
                "save_video": self.output.save_video,
                "output_format": self.output.output_format,
                "codec": self.output.codec,
                "draw_boxes": self.output.draw_boxes,
                "draw_labels": self.output.draw_labels,
                "box_thickness": self.output.box_thickness,
                "font_scale": self.output.font_scale,
            },
        }
        
        with open(path, "w") as f:
            yaml.safe_dump(data, f, default_flow_style=False, sort_keys=False)
