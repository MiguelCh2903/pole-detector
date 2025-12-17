"""Optimized inference engine for RT-DETR video processing."""

import cv2
import torch
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Iterator
from queue import Queue
from threading import Thread
import time
import gc
from tqdm import tqdm

from .config import Config


class VideoReader:
    """Optimized video reader with frame prefetching."""
    
    def __init__(self, video_path: str, config: Config):
        self.video_path = video_path
        self.config = config
        self.cap = cv2.VideoCapture(video_path)
        
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        self.frame_queue = Queue(maxsize=config.performance.prefetch_frames)
        self.stopped = False
        
        if config.performance.async_decode:
            self.thread = Thread(target=self._prefetch_frames, daemon=True)
            self.thread.start()
    
    def _prefetch_frames(self):
        """Prefetch frames in background thread."""
        frame_idx = 0
        while not self.stopped:
            ret, frame = self.cap.read()
            if not ret:
                self.frame_queue.put(None)  # Signal end
                break
            
            # Apply frame skipping
            if self.config.video.skip_frames > 0:
                if frame_idx % (self.config.video.skip_frames + 1) != 0:
                    frame_idx += 1
                    continue
            
            # Apply resizing - optimización: usar interpolación rápida
            if self.config.video.resize_width and self.config.video.resize_height:
                frame = cv2.resize(
                    frame, 
                    (self.config.video.resize_width, self.config.video.resize_height),
                    interpolation=cv2.INTER_LINEAR  # Más rápido que default
                )
            
            self.frame_queue.put((frame_idx, frame))
            frame_idx += 1
            
            # Optimización: liberar memoria cada N frames
            if frame_idx % 50 == 0:
                gc.collect()
    
    def __iter__(self) -> Iterator[Tuple[int, np.ndarray]]:
        """Iterate over video frames."""
        if self.config.performance.async_decode:
            while True:
                item = self.frame_queue.get()
                if item is None:
                    break
                yield item
        else:
            frame_idx = 0
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                # Apply frame skipping
                if self.config.video.skip_frames > 0:
                    if frame_idx % (self.config.video.skip_frames + 1) != 0:
                        frame_idx += 1
                        continue
                
                # Apply resizing - optimización: usar interpolación rápida
                if self.config.video.resize_width and self.config.video.resize_height:
                    frame = cv2.resize(
                        frame, 
                        (self.config.video.resize_width, self.config.video.resize_height),
                        interpolation=cv2.INTER_LINEAR  # Más rápido que default
                    )
                
                yield frame_idx, frame
                frame_idx += 1
    
    def close(self):
        """Release resources."""
        self.stopped = True
        if self.config.performance.async_decode and hasattr(self, 'thread'):
            self.thread.join(timeout=2)
        
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        
        # Limpiar queue
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except:
                break
        
        gc.collect()


class InferenceEngine:
    """Optimized RT-DETR inference engine."""
    
    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device(config.model.device)
        
        # Set number of threads for CPU inference
        if config.model.device == "cpu":
            torch.set_num_threads(config.performance.num_threads)
        
        # Load model
        print(f"Loading model from {config.model.checkpoint_path}...")
        self.model = self._load_model()
        
        # Note: RFDETRBase doesn't have .eval() method, it's always in inference mode
        # Note: JIT compilation not supported with RFDETRBase
        
        print(f"Model loaded on {self.device}")
    
    def _load_model(self) -> torch.nn.Module:
        """Load RT-DETR model from checkpoint."""
        try:
            from rfdetr import RFDETRBase
            
            # Load model with pretrained weights
            model = RFDETRBase(pretrain_weights=self.config.model.checkpoint_path)
            
            # Enable half precision if configured
            if self.config.model.fp16 and self.config.model.device != "cpu":
                model.half()
            
            return model
        except ImportError:
            raise ImportError(
                "rfdetr not installed. Install with: pip install rfdetr"
            )
    
    def preprocess(self, frames: List[np.ndarray]) -> List[np.ndarray]:
        """Preprocess frames for inference."""
        # RF-DETR handles preprocessing internally, just convert BGR to RGB
        # Optimización: convertir in-place cuando sea posible
        processed = []
        for frame in frames:
            # Usar cv2.cvtColor con el mismo array si es contiguous
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            processed.append(frame_rgb)
        
        return processed
    
    def postprocess(
        self, 
        detections: List[dict]
    ) -> List[dict]:
        """Postprocess model outputs."""
        results = []
        
        # RF-DETR returns detections in format: {'boxes': [...], 'scores': [...], 'labels': [...]}
        for detection in detections:
            # Filter by confidence threshold
            if 'scores' in detection and len(detection['scores']) > 0:
                # Optimización: convertir una sola vez y reutilizar
                scores = detection['scores'] if isinstance(detection['scores'], np.ndarray) else np.array(detection['scores'])
                mask = scores > self.config.model.confidence_threshold
                
                boxes = detection['boxes'] if isinstance(detection['boxes'], np.ndarray) else np.array(detection['boxes'])
                labels = detection.get('labels', [0] * len(scores))
                labels = labels if isinstance(labels, np.ndarray) else np.array(labels)
                
                results.append({
                    'boxes': boxes[mask],
                    'scores': scores[mask],
                    'labels': labels[mask]
                })
            else:
                # Reutilizar arrays vacíos pre-definidos
                results.append({
                    'boxes': np.empty((0, 4), dtype=np.float32),
                    'scores': np.empty(0, dtype=np.float32),
                    'labels': np.empty(0, dtype=np.int32)
                })
        
        return results
    
    def draw_detections(
        self, 
        frame: np.ndarray, 
        detections: dict,
        in_place: bool = False
    ) -> np.ndarray:
        """Draw detection boxes on frame."""
        if not self.config.output.draw_boxes:
            return frame
        
        # Optimización: dibujar in-place cuando sea posible para ahorrar memoria
        frame_out = frame if in_place else frame.copy()
        
        boxes = detections['boxes']
        scores = detections['scores']
        
        # Pre-convertir a int una sola vez si hay detecciones
        if len(boxes) > 0:
            boxes_int = boxes.astype(np.int32)
            
            for i, (box, score) in enumerate(zip(boxes_int, scores)):
                x1, y1, x2, y2 = box
                
                # Draw box
                cv2.rectangle(
                    frame_out,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    self.config.output.box_thickness
                )
                
                # Draw label
                if self.config.output.draw_labels:
                    label_text = f"Pole {score:.2f}"
                    cv2.putText(
                        frame_out,
                        label_text,
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        self.config.output.font_scale,
                        (0, 255, 0),
                        2
                    )
        
        return frame_out
    
    def process_video(
        self, 
        video_path: str, 
        output_path: Optional[str] = None
    ) -> dict:
        """Process video and return statistics."""
        print(f"\nProcessing video: {video_path}")
        
        # Initialize video reader
        reader = VideoReader(video_path, self.config)
        
        # Initialize video writer
        writer = None
        if self.config.output.save_video and output_path:
            fourcc = cv2.VideoWriter_fourcc(*self.config.output.codec)
            out_width = self.config.video.resize_width or reader.width
            out_height = self.config.video.resize_height or reader.height
            writer = cv2.VideoWriter(
                output_path,
                fourcc,
                reader.fps / (self.config.video.skip_frames + 1),
                (out_width, out_height)
            )
        
        # Statistics
        total_detections = 0
        frames_processed = 0
        start_time = time.time()
        
        # Process frames
        frame_buffer = []
        frame_indices = []
        
        with torch.inference_mode():
            pbar = tqdm(
                reader, 
                total=reader.total_frames // (self.config.video.skip_frames + 1),
                desc="Processing frames"
            )
            
            for frame_idx, frame in pbar:
                frame_buffer.append(frame)
                frame_indices.append(frame_idx)
                
                # Process batch when buffer is full
                if len(frame_buffer) >= self.config.video.batch_size:
                    # Preprocess
                    batch = self.preprocess(frame_buffer)
                    
                    # Inference - RF-DETR procesa una imagen a la vez
                    results = []
                    for img in batch:
                        detections = self.model.predict(img)
                        results.append(detections)
                    
                    # Postprocess
                    results = self.postprocess(results)
                    
                    # Draw and save
                    for frame, result in zip(frame_buffer, results):
                        total_detections += len(result['boxes'])
                        frames_processed += 1
                        
                        if writer:
                            # Optimización: dibujar in-place para ahorrar memoria
                            frame_out = self.draw_detections(frame, result, in_place=True)
                            writer.write(frame_out)
                        
                        # Update progress
                        avg_fps = frames_processed / (time.time() - start_time)
                        pbar.set_postfix({
                            'FPS': f'{avg_fps:.1f}',
                            'Detections': total_detections
                        })
                    
                    # Optimización: limpiar buffer y liberar memoria
                    frame_buffer.clear()
                    frame_indices.clear()
                    
                    # Liberar memoria periódicamente cada 100 frames
                    if frames_processed % 100 == 0:
                        if self.device.type == 'cuda':
                            torch.cuda.empty_cache()
                        gc.collect()
            
            # Process remaining frames
            if frame_buffer:
                batch = self.preprocess(frame_buffer)
                
                results = []
                for img in batch:
                    detections = self.model.predict(img)
                    results.append(detections)
                
                results = self.postprocess(results)
                
                for frame, result in zip(frame_buffer, results):
                    total_detections += len(result['boxes'])
                    frames_processed += 1
                    
                    if writer:
                        frame_out = self.draw_detections(frame, result, in_place=True)
                        writer.write(frame_out)
                
                # Limpiar buffers finales
                frame_buffer.clear()
                frame_indices.clear()
        
        # Cleanup
        reader.close()
        if writer:
            writer.release()
        
        # Limpieza final de memoria
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
        gc.collect()
        
        # Calculate statistics
        elapsed_time = time.time() - start_time
        avg_fps = frames_processed / elapsed_time if elapsed_time > 0 else 0
        
        stats = {
            'frames_processed': frames_processed,
            'total_detections': total_detections,
            'elapsed_time': elapsed_time,
            'average_fps': avg_fps,
        }
        
        print(f"\n✓ Processing complete!")
        print(f"  Frames processed: {frames_processed}")
        print(f"  Total detections: {total_detections}")
        print(f"  Elapsed time: {elapsed_time:.2f}s")
        print(f"  Average FPS: {avg_fps:.2f}")
        
        if output_path:
            print(f"  Output saved: {output_path}")
        
        return stats
