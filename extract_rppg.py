#!/usr/bin/env python3
"""
RADIANT rPPG Signal Extraction Module

This module extracts rPPG signals from face videos following the RADIANT pipeline:
1. ROI Extraction - detect facial landmarks and select cheek regions
2. Signal Extraction - compute mean RGB values over each ROI per frame
3. Bandpass Filtering - apply 4th-order Butterworth bandpass filter (0.7-4.2 Hz)
4. Chrominance Projection - project RGB signals to chrominance space (De Haan & Jeanne, 2013)
5. Temporal Detrending - remove illumination trends using detrending filter
6. Output Feature Vector - concatenate final temporal rPPG signals

Based on: "RADIANT: Better rPPG Estimation Using Signal Embeddings and Transformer (WACV 2023)"
"""

import cv2
import numpy as np
import mediapipe as mp
from scipy.signal import butter, filtfilt
from scipy import sparse
import argparse
import os
from typing import Tuple, List, Optional


class RADIANTrPPGExtractor:
    """
    RADIANT rPPG Signal Extractor
    
    Extracts clean rPPG signals from face videos for SNN training.
    """
    
    def __init__(self, 
                 patch_size: int = 30,
                 fps: float = 30.0,
                 low_freq: float = 0.7,
                 high_freq: float = 4.2,
                 filter_order: int = 4,
                 detrend_lambda: float = 10.0):
        """
        Initialize the rPPG extractor.
        
        Args:
            patch_size: Size of ROI patches around landmarks
            fps: Video frame rate
            low_freq: Low frequency cutoff for bandpass filter (Hz)
            high_freq: High frequency cutoff for bandpass filter (Hz)
            filter_order: Order of Butterworth filter
            detrend_lambda: Smoothing parameter for detrending
        """
        self.patch_size = patch_size
        self.fps = fps
        self.low_freq = low_freq
        self.high_freq = high_freq
        self.filter_order = filter_order
        self.detrend_lambda = detrend_lambda
        
        # Initialize MediaPipe face mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Define cheek landmark indices (MediaPipe 468-point model)
        # These correspond to cheek regions, avoiding eyes and forehead
        self.cheek_landmarks = [
            # Left cheek landmarks
            36, 47, 50, 100, 101, 116, 117, 118, 119, 123, 126, 147, 187, 203, 205, 206, 207, 216,
            # Right cheek landmarks  
            266, 280, 329, 330, 346, 347, 348, 355, 371, 411, 423, 425, 426, 427, 436
        ]
        
    def extract_frames(self, video_path: str) -> List[np.ndarray]:
        """
        Extract frames from video file.
        
        Args:
            video_path: Path to video file
            
        Returns:
            List of frames as numpy arrays
        """
        cap = cv2.VideoCapture(video_path)
        frames = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
        
        cap.release()
        return frames
    
    def detect_face_landmarks(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Detect facial landmarks using MediaPipe.
        
        Args:
            frame: Input frame as RGB numpy array
            
        Returns:
            Array of landmark coordinates or None if no face detected
        """
        try:
            # Process frame with MediaPipe
            results = self.face_mesh.process(frame)
            
            if not results.multi_face_landmarks:
                return None
            
            # Get the first face landmarks
            face_landmarks = results.multi_face_landmarks[0]
            landmarks = [l for l in face_landmarks.landmark]
            
            # Convert to numpy array
            height, width = frame.shape[:2]
            landmarks_array = np.zeros((468, 2), dtype=np.float32)
            landmarks_array.fill(-1)  # Initialize with invalid coordinates
            
            # Convert normalized coordinates to pixel coordinates
            for idx, landmark in enumerate(landmarks):
                # Check visibility/presence if available, otherwise use all landmarks
                use_landmark = True
                if landmark.HasField('visibility'):
                    use_landmark = landmark.visibility >= 0.5
                elif landmark.HasField('presence'):
                    use_landmark = landmark.presence >= 0.5
                
                if use_landmark:
                    coords = self.mp_drawing._normalized_to_pixel_coordinates(
                        landmark.x, landmark.y, width, height)
                    if coords:
                        landmarks_array[idx, 0] = coords[1]  # y coordinate
                        landmarks_array[idx, 1] = coords[0]  # x coordinate
            
            return landmarks_array
            
        except Exception as e:
            print(f"Error detecting landmarks: {e}")
            return None
    
    def extract_roi_patches(self, frame: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        """
        Extract ROI patches around facial landmarks.
        
        Args:
            frame: Input frame
            landmarks: Facial landmark coordinates
            
        Returns:
            RGB signals from ROI patches
        """
        h, w = frame.shape[:2]
        patch_size = self.patch_size
        half_patch = patch_size // 2
        
        rgb_signals = []
        
        for landmark_idx in self.cheek_landmarks:
            if landmark_idx < len(landmarks):
                y, x = landmarks[landmark_idx]
                
                # Skip invalid landmarks
                if y < 0 or x < 0:
                    rgb_signals.append([0, 0, 0])
                    continue
                
                # Calculate patch boundaries
                y_start = max(0, int(y) - half_patch)
                y_end = min(h, int(y) + half_patch)
                x_start = max(0, int(x) - half_patch)
                x_end = min(w, int(x) + half_patch)
                
                # Extract patch
                patch = frame[y_start:y_end, x_start:x_end]
                
                if patch.size > 0:
                    # Compute mean RGB values
                    mean_rgb = np.mean(patch.reshape(-1, 3), axis=0)
                    rgb_signals.append(mean_rgb)
                else:
                    rgb_signals.append([0, 0, 0])
            else:
                rgb_signals.append([0, 0, 0])
        
        return np.array(rgb_signals)
    
    def bandpass_filter(self, signal: np.ndarray) -> np.ndarray:
        """
        Apply 4th-order Butterworth bandpass filter.
        
        Args:
            signal: Input signal
            
        Returns:
            Filtered signal
        """
        nyquist = self.fps / 2
        low = self.low_freq / nyquist
        high = self.high_freq / nyquist
        
        # Design Butterworth filter
        b, a = butter(self.filter_order, [low, high], btype='band')
        
        # Apply filter
        filtered_signal = filtfilt(b, a, signal, axis=0)
        
        return filtered_signal
    
    def chrominance_projection(self, rgb_signal: np.ndarray) -> np.ndarray:
        """
        Project RGB signals to chrominance space (De Haan & Jeanne, 2013).
        
        Args:
            rgb_signal: RGB signals [num_rois, 3, num_frames]
            
        Returns:
            Chrominance-projected signal
        """
        # Reshape to [num_rois, num_frames, 3] for easier processing
        signal = np.transpose(rgb_signal, (0, 2, 1))  # [num_rois, num_frames, 3]
        
        # Apply CHROM method (De Haan & Jeanne, 2013)
        X = signal  # [num_rois, num_frames, 3]
        
        # Compute chrominance components
        Xcomp = 3 * X[:, :, 0] - 2 * X[:, :, 1]  # [num_rois, num_frames]
        Ycomp = 1.5 * X[:, :, 0] + X[:, :, 1] - 1.5 * X[:, :, 2]  # [num_rois, num_frames]
        
        # Compute alpha parameter
        sX = np.std(Xcomp, axis=1, keepdims=True)  # [num_rois, 1]
        sY = np.std(Ycomp, axis=1, keepdims=True)  # [num_rois, 1]
        alpha = sX / (sY + 1e-8)  # Avoid division by zero
        
        # Compute final rPPG signal
        rppg_signal = Xcomp - alpha * Ycomp  # [num_rois, num_frames]
        
        return rppg_signal
    
    def temporal_detrending(self, signal: np.ndarray) -> np.ndarray:
        """
        Remove illumination trends using detrending filter.
        
        Args:
            signal: Input signal [num_rois, num_frames]
            
        Returns:
            Detrended signal
        """
        num_rois, num_frames = signal.shape
        detrended_signal = np.zeros_like(signal)
        
        # Detrending parameters
        l = num_frames / self.detrend_lambda  # lambda parameter
        I = np.eye(num_frames)
        
        # Create second-order difference matrix
        D2 = sparse.diags([1, -2, 1], [0, 1, 2], shape=(num_frames-2, num_frames)).toarray()
        
        # Compute H matrix
        Hinv = np.linalg.inv(I + l**2 * (D2.T @ D2))
        
        # Apply detrending to each ROI
        for i in range(num_rois):
            detrended_signal[i] = (I - Hinv) @ signal[i]
        
        return detrended_signal
    
    def extract_rppg(self, video_path: str) -> np.ndarray:
        """
        Extract rPPG signal from video file.
        
        Args:
            video_path: Path to video file
            
        Returns:
            rPPG feature vector as numpy array
        """
        print(f"Processing video: {video_path}")
        
        # Step 1: Extract frames
        print("Extracting frames...")
        frames = self.extract_frames(video_path)
        if not frames:
            raise ValueError("No frames extracted from video")
        
        print(f"Extracted {len(frames)} frames")
        
        # Step 2: ROI Extraction and Signal Extraction
        print("Extracting ROI signals...")
        rgb_signals = []
        
        for i, frame in enumerate(frames):
            if i % 30 == 0:  # Progress indicator
                print(f"Processing frame {i}/{len(frames)}")
            
            # Detect facial landmarks
            landmarks = self.detect_face_landmarks(frame)
            
            if landmarks is not None:
                # Extract ROI patches and compute RGB signals
                roi_rgb = self.extract_roi_patches(frame, landmarks)
                rgb_signals.append(roi_rgb)
            else:
                # If no face detected, use zeros
                roi_rgb = np.zeros((len(self.cheek_landmarks), 3))
                rgb_signals.append(roi_rgb)
        
        # Convert to numpy array: [num_frames, num_rois, 3]
        rgb_signals = np.array(rgb_signals)
        print(f"RGB signals shape: {rgb_signals.shape}")
        
        # Step 3: Bandpass Filtering
        print("Applying bandpass filtering...")
        # Reshape for filtering: [num_rois, 3, num_frames]
        rgb_signals_filtered = np.transpose(rgb_signals, (1, 2, 0))
        
        # Apply bandpass filter to each channel of each ROI
        for roi_idx in range(rgb_signals_filtered.shape[0]):
            for channel_idx in range(3):
                rgb_signals_filtered[roi_idx, channel_idx] = self.bandpass_filter(
                    rgb_signals_filtered[roi_idx, channel_idx]
                )
        
        # Step 4: Chrominance Projection
        print("Applying chrominance projection...")
        rppg_signals = self.chrominance_projection(rgb_signals_filtered)
        
        # Step 5: Temporal Detrending
        print("Applying temporal detrending...")
        rppg_signals_detrended = self.temporal_detrending(rppg_signals)
        
        # Step 6: Output Feature Vector
        print("Creating feature vector...")
        # Concatenate all ROI signals into a single feature vector
        feature_vector = rppg_signals_detrended.flatten()
        
        # Normalize the feature vector
        feature_vector = (feature_vector - np.mean(feature_vector)) / (np.std(feature_vector) + 1e-8)
        
        print(f"Final feature vector shape: {feature_vector.shape}")
        
        return feature_vector


def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(description='Extract rPPG signals from face videos')
    parser.add_argument('video_path', help='Path to input video file')
    parser.add_argument('--output', '-o', help='Output file path (.npy or .csv)')
    parser.add_argument('--fps', type=float, default=30.0, help='Video frame rate')
    parser.add_argument('--patch_size', type=int, default=30, help='ROI patch size')
    parser.add_argument('--low_freq', type=float, default=0.7, help='Low frequency cutoff (Hz)')
    parser.add_argument('--high_freq', type=float, default=4.2, help='High frequency cutoff (Hz)')
    
    args = parser.parse_args()
    
    # Check if video file exists
    if not os.path.exists(args.video_path):
        print(f"Error: Video file '{args.video_path}' not found")
        return
    
    # Initialize extractor
    extractor = RADIANTrPPGExtractor(
        patch_size=args.patch_size,
        fps=args.fps,
        low_freq=args.low_freq,
        high_freq=args.high_freq
    )
    
    try:
        # Extract rPPG signal
        feature_vector = extractor.extract_rppg(args.video_path)
        
        # Save output
        if args.output:
            output_path = args.output
        else:
            # Generate default output path
            base_name = os.path.splitext(os.path.basename(args.video_path))[0]
            output_path = f"{base_name}_rppg_features.npy"
        
        if output_path.endswith('.csv'):
            np.savetxt(output_path, feature_vector, delimiter=',')
            print(f"Features saved to {output_path} (CSV format)")
        else:
            np.save(output_path, feature_vector)
            print(f"Features saved to {output_path} (NumPy format)")
        
        print(f"Extraction completed successfully!")
        print(f"Feature vector shape: {feature_vector.shape}")
        print(f"Feature vector stats: mean={np.mean(feature_vector):.4f}, std={np.std(feature_vector):.4f}")
        
    except Exception as e:
        print(f"Error during extraction: {e}")
        raise


if __name__ == "__main__":
    main()
