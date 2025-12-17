"""Command Line Interface for Pole Detector."""

import click
from pathlib import Path
from .config import Config
from .inference import InferenceEngine


@click.group()
@click.version_option(version="0.1.0")
def cli():
    """Pole Detector - Optimized RT-DETR Video Inference."""
    pass


@cli.command()
@click.argument("video_path", type=click.Path(exists=True))
@click.option(
    "--config", 
    "-c", 
    type=click.Path(exists=True),
    help="Path to YAML configuration file"
)
@click.option(
    "--output", 
    "-o", 
    type=click.Path(),
    help="Output video path (default: input_name_output.mp4)"
)
@click.option(
    "--checkpoint",
    type=click.Path(exists=True),
    help="Path to model checkpoint (overrides config)"
)
@click.option(
    "--device",
    type=click.Choice(["cpu", "cuda", "mps"]),
    help="Device to use for inference (overrides config)"
)
@click.option(
    "--batch-size",
    type=int,
    help="Batch size for processing (overrides config)"
)
@click.option(
    "--skip-frames",
    type=int,
    help="Number of frames to skip (0 = process all, overrides config)"
)
@click.option(
    "--confidence",
    type=float,
    help="Confidence threshold (overrides config)"
)
@click.option(
    "--threads",
    type=int,
    help="Number of CPU threads (overrides config)"
)
@click.option(
    "--no-save",
    is_flag=True,
    help="Don't save output video"
)
def infer(
    video_path,
    config,
    output,
    checkpoint,
    device,
    batch_size,
    skip_frames,
    confidence,
    threads,
    no_save
):
    """Run inference on a video file."""
    
    # Load configuration
    if config:
        cfg = Config.from_yaml(Path(config))
        click.echo(f"Loaded configuration from: {config}")
    else:
        cfg = Config()
        click.echo("Using default configuration")
    
    # Override with command line arguments
    if checkpoint:
        cfg.model.checkpoint_path = checkpoint
    if device:
        cfg.model.device = device
    if batch_size:
        cfg.video.batch_size = batch_size
    if skip_frames is not None:
        cfg.video.skip_frames = skip_frames
    if confidence:
        cfg.model.confidence_threshold = confidence
    if threads:
        cfg.performance.num_threads = threads
    if no_save:
        cfg.output.save_video = False
    
    # Generate output path if not provided
    if output is None and cfg.output.save_video:
        video_path_obj = Path(video_path)
        output = str(
            video_path_obj.parent / f"{video_path_obj.stem}_output.{cfg.output.output_format}"
        )
    
    # Initialize inference engine
    try:
        engine = InferenceEngine(cfg)
    except Exception as e:
        click.echo(f"Error loading model: {e}", err=True)
        return 1
    
    # Process video
    try:
        stats = engine.process_video(video_path, output if cfg.output.save_video else None)
        return 0
    except Exception as e:
        click.echo(f"Error processing video: {e}", err=True)
        return 1


@cli.command()
@click.argument("output_path", type=click.Path(), default="config.yaml")
def init_config(output_path):
    """Generate a default configuration file."""
    
    cfg = Config()
    output_path_obj = Path(output_path)
    
    # Create directory if it doesn't exist
    output_path_obj.parent.mkdir(parents=True, exist_ok=True)
    
    # Save configuration
    cfg.to_yaml(output_path_obj)
    
    click.echo(f"✓ Configuration file created: {output_path}")
    click.echo("\nEdit this file to customize parameters for your PC:")
    click.echo(f"  - CPU threads: {cfg.performance.num_threads}")
    click.echo(f"  - Batch size: {cfg.video.batch_size}")
    click.echo(f"  - Device: {cfg.model.device}")
    click.echo(f"  - Frame skipping: {cfg.video.skip_frames}")
    click.echo("\nRun inference with: pole-detector infer <video> -c config.yaml")


@cli.command()
def benchmark():
    """Run a performance benchmark."""
    
    click.echo("Running performance benchmark...")
    click.echo("\nThis will test different configurations to find optimal settings.")
    click.echo("(Not implemented yet - coming soon!)")


if __name__ == "__main__":
    cli()
